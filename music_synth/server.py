"""MCP tools. Every path an agent sends is resolved inside the workspace before anything touches it."""

import base64
import math
import os
import re
import sys
import tomllib
from pathlib import Path

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import FileResponse, PlainTextResponse

from .engines import Processes, cpu_threads as resolve_cpu_threads, make_runners, require_engine
from .jobs import JobQueue
from .yue2 import Yue2, abc_duration

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
MAX_INLINE_BYTES = 8 * 1024 * 1024
F0_METHODS = ("crepe", "rmvpe", "fcpe", "hybrid[crepe+rmvpe]", "hybrid[crepe+fcpe]", "hybrid[rmvpe+fcpe]",
              "hybrid[crepe+rmvpe+fcpe]")  # Applio core.py infer --f0-method choices


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    config = tomllib.loads(path.read_text("utf-8")) if path.is_file() else {}  # songs only need the env settings
    # $MUSIC_SYNTH_WORKSPACE wins; a relative workspace is next to config.toml.
    workspace = os.environ.get("MUSIC_SYNTH_WORKSPACE") or config.get("workspace", "workspace")
    workspace = (path.parent / workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    config["workspace"] = workspace
    return config


def safe_name(name: str) -> str:
    if not SAFE_NAME.match(name) or name.endswith(".") or name.split(".")[0].upper() in WINDOWS_RESERVED:
        raise ToolError(f"unsafe name {name!r}: use letters, digits, '.', '_' or '-' (max 64)")
    return name


def in_range(label: str, value: int | float, low: int | float, high: int | float) -> int | float:
    if not low <= value <= high:
        raise ToolError(f"{label} must be between {low} and {high}")
    return value


def build_server(config: dict, public_url: str | None = None) -> MCPServer:
    workspace: Path = config["workspace"]
    yue = Yue2(config, workspace / "yue2.log")
    processes = Processes()
    jobs = JobQueue(workspace, make_runners(config, workspace, yue, processes), config, yue, processes)
    mcp = MCPServer("music-synth")
    mcp.jobs, mcp.yue = jobs, yue  # exposed for tests
    try:
        yue.start()  # the model loads lazily, so this returns at once; the first song waits for /health
    except RuntimeError as err:
        print(f"music-synth: {err}", file=sys.stderr)  # the song job reports it again

    def inside(path: str, must_exist: bool = True) -> Path:
        resolved = (workspace / path).resolve()
        if not resolved.is_relative_to(workspace):
            raise ToolError(f"path {path!r} is outside the workspace")
        if must_exist and not resolved.is_file():
            raise ToolError(f"file not found in workspace: {path}")
        return resolved

    def audio_source(input: str) -> Path:
        """A workspace audio path, or the job_id of a finished song job (its song)."""
        if "/" not in input and "\\" not in input:  # a job_id: use that job's finished song
            try:
                status = jobs.status(input)
                if status["state"] != "done":
                    raise ToolError(f"job {input} is {status['state']}, not done")
                outputs = status["outputs"]
            except ToolError as err:
                if "unknown job_id" not in str(err):
                    raise
                outputs = None
            if outputs is not None:
                audio = [o for o in outputs if o.lower().endswith((".mp3", ".wav", ".flac", ".ogg", ".m4a"))]
                if not audio:
                    raise ToolError(f"job {input} has no finished audio output")
                return workspace / audio[0]
        return inside(input)

    @mcp.tool()
    async def generate_song(ctx: Context, style: str, lyrics: str, duration: int | None = None, seed: int | None = None,
                            options: dict | None = None, title: str | None = None, abc: str | None = None,
                            cot: str | None = None, adapter: str | None = None) -> dict:
        """Start a YuE2 song job and return its job_id. style is comma-separated tags (genre, mood, instruments,
        vocal type, bpm); lyrics may use [verse]/[chorus] tags; duration is the target length in seconds.
        seed fixes the acoustic noise. abc is an ABC score to play (the text, or a workspace path such as the
        score.abc of an audio_to_abc or song job) instead of letting YuE2 write one; with abc, duration becomes at
        least the score's length plus 10% and 2 s (max 600), and may be left out. cot is YuE2's planning mode: full
        (a chord-annotated score, the default), melody (melody only; use a melody score from audio_to_abc) or off
        (no score). With full or melody the score played is saved as score.abc next to the song, and copied with it.
        adapter names a LoRA .safetensors file (or folder) in yue-server's --adapters folder, at strength 1.
        options is merged into YuE2's request JSON for any other field, e.g. lm_seed (planning seed), steps,
        cfg_scale, output_format (mp3, wav16, wav24, wav32), mp3_bitrate, adapters (several, with a scale); the
        named parameters win over options. Reference:
        https://github.com/ServeurpersoCom/yue2.cpp/blob/master/docs/ARCHITECTURE.md#request-json-reference
        When done, job_status shows the seeds used (seed, lm_seed) and score, and the song's replay request is saved
        next to it as song.json. title only names the copy in the output folder. Several calls in a row, or one
        generate_songs call, queue up and run one after another. When a job ends, a notifications/message (logger
        "music-synth") with its final state is sent to the connected clients; job_status always works too."""
        jobs.listen(ctx.session)
        return {"job_id": jobs.submit("generate_song", song_params(style, lyrics, duration, seed, options, title,
                                                                   abc, cot, adapter))}

    def song_params(style: str, lyrics: str, duration: int | None, seed: int | None, options: dict | None,
                    title: str | None, abc: str | None = None, cot: str | None = None,
                    adapter: str | None = None) -> dict:
        if not (style.strip() or lyrics.strip()) or len(style) > 1000 or len(lyrics) > 10000:
            raise ToolError("give a style and/or lyrics: style up to 1000 characters, lyrics up to 10000")
        params = {**(options or {}), "style": style, "lyrics": lyrics}
        if abc:
            if "\n" not in abc.strip():  # one line: a workspace path
                abc = inside(abc).read_text("utf-8", errors="replace")
            budget = abc_duration(abc)
            if budget <= 2:
                raise ToolError("abc has no measures: give an ABC score (X:, M:, L:, Q:, K: headers, then bars)")
            duration = min(600, max(duration or 0, budget))
            params["abc"] = abc
        if duration is None:
            raise ToolError("give a duration in seconds, or an abc score to take it from")
        params["duration"] = in_range("duration", duration, 10, 600)
        if cot is not None:
            if cot not in ("full", "melody", "off"):
                raise ToolError("cot must be full, melody or off")
            params["cot"] = cot
        if adapter:
            params["adapters"] = [{"name": adapter, "scale": 1.0}]
        if seed is not None:
            params["seed"] = seed
        if title:
            params["title"] = title
        return params

    @mcp.tool()
    async def generate_songs(ctx: Context, songs: list[dict]) -> dict:
        """Queue several YuE2 songs at once and return their job_ids in the same order. Each song takes the same
        fields as generate_song: style, lyrics, duration, and optional seed, options, title, abc, cot and adapter. They run one after
        another in the background, and a song that fails does not stop the next ones. If any song is invalid,
        nothing is queued."""
        jobs.listen(ctx.session)
        prepared = []
        for i, song in enumerate(songs):
            try:
                prepared.append(song_params(str(song.get("style", "")), str(song.get("lyrics", "")),
                                            song.get("duration"), song.get("seed"), song.get("options"),
                                            song.get("title"), song.get("abc"), song.get("cot"), song.get("adapter")))
            except (ToolError, KeyError, TypeError, AttributeError) as err:
                detail = err if isinstance(err, ToolError) else "needs duration (or abc), and style and/or lyrics"
                raise ToolError(f"songs[{i}]: {detail}") from None
        return {"job_ids": [jobs.submit("generate_song", params) for params in prepared]}

    @mcp.tool()
    def train_voice(name: str, clips_dir: str, epochs: int = 300) -> dict:
        """Start an RVC training job (Applio) on a workspace folder of clean vocal clips.
        The model lands in models/<name>/<name>.pth and .index."""
        require_engine(config, "applio")
        clips = (workspace / clips_dir).resolve()
        if not clips.is_relative_to(workspace) or not clips.is_dir():
            raise ToolError(f"clips_dir must be a folder inside the workspace: {clips_dir}")
        params = {"name": safe_name(name), "clips_dir": str(clips), "epochs": in_range("epochs", epochs, 1, 2000)}
        return {"job_id": jobs.submit("train_voice", params)}

    @mcp.tool()
    def convert_voice(input: str, model: str, pitch_shift: int = 0, f0_method: str | None = None,
                      index_rate: float | None = None, protect: float | None = None,
                      rmvpe_thred: float = 0.03, f0_floor: float = 0.0, clean_f0: bool = False,
                      octave_clamp_max_frames: int = 80, octave_clamp_context_frames: int = 60,
                      octave_clamp_single_sided: bool = True, f0_ceiling: float = 0.0,
                      f0_octave_fixes: list[list[float]] | None = None, cpu_threads: int | None = None) -> dict:
        """Start an RVC job that turns a vocal track into the voice of a trained model (semitone pitch_shift).
        f0_method is Applio's pitch extractor: crepe, rmvpe (Applio's default), fcpe, or a hybrid such as
        hybrid[crepe+rmvpe], hybrid[crepe+fcpe], hybrid[rmvpe+fcpe] or hybrid[crepe+rmvpe+fcpe]; try another one if
        notes come out an octave off. index_rate (0 to 1) sets how much the model's index shapes the voice, and
        protect (0 to 0.5) keeps consonants and breaths from artifacts. Unset means Applio defaults.
        rmvpe_thred (0 to 1, default 0.03) is RMVPE's voicing threshold: lower keeps softer notes, higher drops more
        noise. clean_f0 cleans RMVPE's pitch curve before synthesis: it drops non-finite values and values under
        f0_floor (Hz, default 0 = off, typically 75 to 115), drops voiced blips of 3 frames or less, trims up to 5
        frames at a phrase end that plunge or jump about 7 semitones, and median-filters single-frame jumps.
        f0_floor above 0 turns the cleanup on too.
        The cleanup's octave clamp snaps short octave flips back; octave_clamp_max_frames (default 80, about 0.8 s) is
        the longest flip it snaps, 0 turns the clamp off. octave_clamp_context_frames (default 60) is how many frames
        on each side it checks for voiced context. octave_clamp_single_sided (default true) also snaps a flip that has
        voiced context on only one side, such as next to a breath or silence; false needs both sides.
        f0_ceiling (Hz, default 0 = off) makes values above it unvoiced, like f0_floor does below it.
        f0_octave_fixes is a list of [start_s, end_s, factor]: voiced frames from start_s to end_s (seconds) are
        multiplied by factor (0.5 = one octave down, 2 = one up). Fixes run last, after the cleanup, so the clamp
        cannot undo them. f0_ceiling and f0_octave_fixes apply even when the cleanup is off.
        All of these only affect RMVPE (the default f0_method). When any is set, each pitch extraction logs one line
        starting with [f0] to the job log.
        cpu_threads caps the CPU threads Applio may use (default: half the logical cores, or MUSIC_SYNTH_CPU_THREADS /
        [engines.applio] cpu_threads); 0 means no cap. On Windows the conversion also runs at below-normal priority.
        The job log gets one line starting with [device] saying whether PyTorch sees CUDA."""
        require_engine(config, "applio")
        model_dir = workspace / "models" / safe_name(model)
        if not (model_dir / f"{model}.pth").is_file() or not (model_dir / f"{model}.index").is_file():
            raise ToolError(f"model {model!r} not found; train it first with train_voice")
        params = {"input": str(inside(input)), "model": model,
                  "pitch_shift": in_range("pitch_shift", pitch_shift, -24, 24)}
        if f0_method is not None:
            if f0_method not in F0_METHODS:
                raise ToolError(f"f0_method must be one of {', '.join(F0_METHODS)}")
            params["f0_method"] = f0_method
        if index_rate is not None:
            params["index_rate"] = in_range("index_rate", index_rate, 0, 1)
        if protect is not None:
            params["protect"] = in_range("protect", protect, 0, 0.5)
        clamp = (octave_clamp_max_frames, octave_clamp_context_frames, octave_clamp_single_sided)
        if (rmvpe_thred, f0_floor, clean_f0, clamp, f0_ceiling, f0_octave_fixes) != (0.03, 0.0, False, (80, 60, True), 0.0, None):
            for label, value, low in (("octave_clamp_max_frames", octave_clamp_max_frames, 0),
                                      ("octave_clamp_context_frames", octave_clamp_context_frames, 1)):
                if not isinstance(value, int) or isinstance(value, bool) or value < low:
                    raise ToolError(f"{label} must be an integer >= {low}")
            if not isinstance(octave_clamp_single_sided, bool):
                raise ToolError("octave_clamp_single_sided must be true or false")
            f0_ceiling = in_range("f0_ceiling", f0_ceiling, 0, 4000)
            f0_floor = in_range("f0_floor", f0_floor, 0, 1100)
            if f0_floor > 0 and f0_ceiling > 0 and f0_ceiling <= f0_floor:
                raise ToolError("f0_ceiling must be above f0_floor")
            fixes = []
            if f0_octave_fixes is not None and not isinstance(f0_octave_fixes, list):
                raise ToolError("f0_octave_fixes must be a list of [start_s, end_s, factor]")
            for fix in f0_octave_fixes or []:
                if (not isinstance(fix, (list, tuple)) or len(fix) != 3
                        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                                   for v in fix)):
                    raise ToolError("each f0_octave_fixes entry must be three finite numbers [start_s, end_s, factor]")
                start, end, factor = fix
                if start < 0 or end <= start or not 0.25 <= factor <= 4:
                    raise ToolError("each f0_octave_fixes entry needs 0 <= start_s < end_s and 0.25 <= factor <= 4")
                fixes.append([float(start), float(end), float(factor)])
            params.update(rmvpe_thred=in_range("rmvpe_thred", rmvpe_thred, 0, 1), f0_floor=f0_floor, clean_f0=clean_f0,
                          octave_clamp_max_frames=octave_clamp_max_frames,
                          octave_clamp_context_frames=octave_clamp_context_frames,
                          octave_clamp_single_sided=octave_clamp_single_sided, f0_ceiling=f0_ceiling,
                          f0_octave_fixes=fixes)
        if cpu_threads is not None and (not isinstance(cpu_threads, int) or isinstance(cpu_threads, bool)
                                        or cpu_threads < 0):
            raise ToolError("cpu_threads must be an integer >= 0 (0 = uncapped)")
        try:
            resolve_cpu_threads(config, cpu_threads)  # checks MUSIC_SYNTH_CPU_THREADS / [engines.applio] cpu_threads too
        except ValueError as err:
            raise ToolError(str(err)) from None
        if cpu_threads is not None:
            params["cpu_threads"] = cpu_threads
        return {"job_id": jobs.submit("convert_voice", params)}

    @mcp.tool()
    async def separate_stems(ctx: Context, input: str, splitter: str = "roformer", model: str | None = None,
                             shifts: int | None = None, overlap: int | None = None) -> dict:
        """Start a job that splits a song into vocals.wav and no_vocals.wav. input is a workspace audio path, or the
        job_id of a finished song job (its song is used). splitter roformer (default) runs audio-separator with the
        BS-Roformer model, which is cleaner before convert_voice but slower (about 30 min per song on CPU); demucs
        runs Demucs. Each runs through uvx in its own Python 3.11 environment unless SEPARATOR_CMD / DEMUCS_CMD or
        [engines.separator] / [engines.demucs] command says otherwise; the first run downloads it and its model.
        model: for roformer an audio-separator model file (default model_bs_roformer_ep_317_sdr_12.9755.ckpt, see
        audio-separator --list_models); for demucs a Demucs model (-n), e.g. htdemucs_ft. overlap (roformer, 2 to 50,
        default 2) is --mdxc_overlap: higher is slower and a little cleaner. shifts (demucs, --shifts) averages that
        many randomly shifted splits, which is slower too. Unset means the splitter's defaults."""
        jobs.listen(ctx.session)
        if splitter not in ("roformer", "demucs"):
            raise ToolError("splitter must be roformer or demucs")
        if (shifts if splitter == "roformer" else overlap) is not None:
            raise ToolError("shifts is for splitter demucs, overlap for splitter roformer")
        params = {"input": str(audio_source(input)), "splitter": "separator" if splitter == "roformer" else "demucs"}
        if model is not None:
            params["model"] = safe_name(model)
        if shifts is not None:
            params["shifts"] = in_range("shifts", shifts, 0, 10)
        if overlap is not None:
            params["overlap"] = in_range("overlap", overlap, 2, 50)
        return {"job_id": jobs.submit("separate_stems", params)}

    @mcp.tool()
    async def audio_to_abc(ctx: Context, input: str, mode: str = "full") -> dict:
        """Start a SheetSage2 job (run by yue-server, which needs --transcriber) that writes the ABC score it hears
        in a recording as score.abc. input is a workspace audio path, or the job_id of a finished song job. mode full
        keeps the chord symbols (for cot full), melody keeps only the vocal and instrumental melody (for cot melody).
        Edit the score if you like, then pass its path as generate_song's abc to render the song again at its full length."""
        jobs.listen(ctx.session)
        if mode not in ("full", "melody"):
            raise ToolError("mode must be full or melody")
        return {"job_id": jobs.submit("audio_to_abc", {"input": str(audio_source(input)), "mode": mode})}

    @mcp.tool()
    def mix(vocals: str, instrumental: str, vocal_gain_db: float = 0.0) -> dict:
        """Start an ffmpeg job that lays a vocal track over an instrumental."""
        require_engine(config, "ffmpeg")
        params = {"vocals": str(inside(vocals)), "instrumental": str(inside(instrumental)),
                  "vocal_gain_db": in_range("vocal_gain_db", vocal_gain_db, -30, 30)}
        return {"job_id": jobs.submit("mix", params)}

    @mcp.tool()
    def put_file(name: str, content_base64: str) -> dict:
        """Store an input file (e.g. a reference clip) under inputs/ and return its workspace path.
        name may include sub-folders, e.g. "singer-clips/01.wav"."""
        # shortcut: base64 in a tool call suits clips of a few MB; add an HTTP upload route for bigger files.
        parts = [safe_name(part) for part in name.replace("\\", "/").split("/")]
        target = inside("/".join(["inputs", *parts]), must_exist=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            content = base64.b64decode(content_base64, validate=True)
        except ValueError:
            raise ToolError("content_base64 is not valid base64") from None
        target.write_bytes(content)
        return {"path": target.relative_to(workspace).as_posix()}

    @mcp.tool()
    async def cancel_job(ctx: Context, job_id: str) -> dict:
        """Cancel a queued or running job. A queued job is dropped before it starts. A running song is canceled in
        YuE2 (if YuE2 does not accept that, yue-server is stopped and started again when autostart is on). A running
        stem, voice or mix job has its process tree killed. The job ends as canceled, and the usual completion
        notice is sent. A job that already finished, or an unknown job_id, is left as it is and reported."""
        jobs.listen(ctx.session)
        return jobs.cancel(job_id)

    @mcp.tool()
    async def job_status(ctx: Context, job_id: str) -> dict:
        """State (queued/running/done/error/canceled), outputs and the log tail (a list of lines) of a job. copied_to lists
        the files copied to the output folder; warning is set when the job finished but they could not be copied."""
        jobs.listen(ctx.session)
        return jobs.status(job_id)

    @mcp.tool()
    def get_file(path: str) -> dict:
        """Fetch a workspace file: a download URL in HTTP mode, otherwise base64 content (small files only)."""
        file = inside(path)
        relative = file.relative_to(workspace).as_posix()
        if public_url:
            return {"path": relative, "url": f"{public_url}/files/{relative}"}
        if file.stat().st_size > MAX_INLINE_BYTES:
            raise ToolError("file is too large to send inline; run the server with --http to download it")
        return {"path": relative, "content_base64": base64.b64encode(file.read_bytes()).decode()}

    @mcp.custom_route("/files/{path:path}", methods=["GET"])
    async def download(request: Request):
        try:
            return FileResponse(inside(request.path_params["path"]))
        except ToolError as err:
            return PlainTextResponse(str(err), status_code=404)

    return mcp
