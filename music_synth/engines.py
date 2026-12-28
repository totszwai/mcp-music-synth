"""Engine runners. Applio, Demucs, audio-separator and ffmpeg are subprocesses (all but ffmpeg in their own venv, since
their torch versions conflict); songs come from the YuE2 HTTP server."""

import json
import os
import sys
import signal
import threading
import time
import shlex
import shutil
import subprocess
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from .yue2 import Canceled, Yue2

RVC_SAMPLE_RATE = "40000"
STEM_COMMANDS = {  # splitter -> default command; DEMUCS_CMD / SEPARATOR_CMD or [engines.<name>] command replace it
    "demucs": ["uvx", "--python", "3.11", "--from", "demucs", "--with", "numpy", "demucs"],
    "separator": ["uvx", "--python", "3.11", "--from", "audio-separator[cpu]==0.49.1", "audio-separator"],
}
STEM_TIMEOUTS_S = {"demucs": 1800, "separator": 7200}  # BS-Roformer at overlap 2 takes ~30 min per song on CPU
F0_RUNNER = str(Path(__file__).with_name("applio_runner.py"))  # convert_voice F0 options
SEPARATOR_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


class Processes:
    """The subprocess of the job running now, so cancel_job can kill its whole tree."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.stopping = threading.Event()

    def wait(self, proc: subprocess.Popen, timeout: float | None = None) -> int:
        self.proc = proc
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            while True:
                if self.stopping.is_set():
                    kill_tree(proc)
                    raise Canceled("canceled")
                try:
                    code = proc.wait(0.2)
                    if self.stopping.is_set():  # cancel_job killed it
                        raise Canceled("canceled")
                    return code
                except subprocess.TimeoutExpired:
                    if deadline is not None and time.monotonic() > deadline:
                        kill_tree(proc)
                        raise
        finally:
            self.proc = None

    def cancel(self) -> None:
        self.stopping.set()
        if self.proc:
            kill_tree(self.proc)


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill a process and its children (uvx starts Demucs as a child)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the child is its own session leader
        except ProcessLookupError:
            pass
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()


def applio_engine(config: dict) -> dict:
    """Env APPLIO_DIR (an Applio clone: env/python.exe + core.py, run from the clone) and APPLIO_CMD (replaces the
    command); [engines.applio] in config.toml is the fallback."""
    engine = dict(config.get("engines", {}).get("applio") or {})
    root = os.environ.get("APPLIO_DIR", "").strip().replace("\\", "/")
    if root:
        python = "env/python.exe" if os.name == "nt" else ".venv/bin/python"  # run-install.bat vs run-install.sh
        engine.update(command=[f"{root}/{python}", f"{root}/core.py"], cwd=root)
    override = os.environ.get("APPLIO_CMD", "").strip()
    if override:
        engine["command"] = shlex.split(override.replace("\\", "/"))
    if not engine.get("cwd"):  # Applio loads rvc/models/... relative to its cwd: run it from the folder holding core.py
        core = next((Path(arg) for arg in engine.get("command", []) if arg.replace("\\", "/").endswith("/core.py")), None)
        if core is not None:
            engine["cwd"] = str(core.resolve().parent)
    return engine


def require_engine(config: dict, name: str) -> dict:
    """Return the engine's config, or raise a clear error if it is not set up."""
    engine = applio_engine(config) if name == "applio" else config.get("engines", {}).get(name) or {}
    command = engine.get("command") or []
    if not command:
        raise ToolError(f"engine '{name}' is not configured: set [engines.{name}] command in config.toml")
    if not (Path(command[0]).is_file() or shutil.which(command[0])):
        raise ToolError(f"engine '{name}' not found: {command[0]} (check [engines.{name}] in config.toml)")
    return engine


CPU_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def cpu_threads(config: dict, override: int | None = None) -> int:
    """convert_voice's cpu_threads, else env MUSIC_SYNTH_CPU_THREADS, else [engines.applio] cpu_threads, else half the
    logical cores. 0 = uncapped."""
    value, label = override, "cpu_threads"
    if value is None:
        value, label = os.environ.get("MUSIC_SYNTH_CPU_THREADS"), "MUSIC_SYNTH_CPU_THREADS"
    if value is None or (isinstance(value, str) and not value.strip()):
        value, label = (config.get("engines", {}).get("applio") or {}).get("cpu_threads"), "[engines.applio] cpu_threads"
    if value is None:
        return max(1, (os.cpu_count() or 2) // 2)
    try:
        threads = int(str(value).strip())
    except ValueError:
        threads = -1
    if isinstance(value, float) and not value.is_integer():
        threads = -1
    if isinstance(value, bool) or threads < 0:
        raise ValueError(f"{label} must be an integer >= 0 (0 = uncapped), not {value!r}")
    return threads


def run_engine(config: dict, name: str, args: list[str], log_path: Path, env: dict | None = None,
               processes: Processes | None = None, below_normal: bool = False) -> None:
    engine = require_engine(config, name)
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **(env or {})}
    with open(log_path, "ab") as log:
        log.write(f"$ {name} {' '.join(args)}\n".encode())
        log.flush()
        command = engine["command"]
        if args and args[0] == F0_RUNNER:  # the F0 runner stands in for core.py, keeping any interpreter flags
            command = command[:next(i for i, arg in enumerate(command)
                                    if arg.replace("\\", "/").endswith("core.py"))]
        proc = subprocess.Popen(
            [*command, *args], cwd=engine.get("cwd"), env=child_env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console pop-ups on Windows
            | (getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
               if below_normal and sys.platform == "win32" else 0),  # the desktop goes first
            start_new_session=os.name != "nt",
        )
        code = (processes or Processes()).wait(proc)
    if code != 0:
        raise RuntimeError(f"{name} exited with code {code}; see log_tail")


def stem_command(config: dict, name: str) -> list[str]:
    """Env <NAME>_CMD; [engines.<name>] command in config.toml; else the splitter through uvx in its own env."""
    override = os.environ.get(f"{name.upper()}_CMD", "").strip()
    if override:
        return shlex.split(override.replace("\\", "/"))
    return list((config.get("engines", {}).get(name) or {}).get("command") or STEM_COMMANDS[name])


def stem_timeout(config: dict, name: str) -> float:
    value = str(os.environ.get(f"{name.upper()}_TIMEOUT")
                or (config.get("engines", {}).get(name) or {}).get("timeout") or STEM_TIMEOUTS_S[name])
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"{name.upper()}_TIMEOUT must be a number of seconds, not {value!r}") from None


def _relative(workspace: Path, paths: list[Path]) -> list[str]:
    return [path.resolve().relative_to(workspace).as_posix() for path in paths]


def _require_files(paths: list[Path], what: str) -> list[Path]:
    # Applio's CLI prints failures and still exits 0, so the files are the only reliable signal.
    if not paths or not all(path.is_file() for path in paths):
        raise RuntimeError(f"{what} produced no output; see log_tail")
    return paths


def make_runners(config: dict, workspace: Path, yue: Yue2, processes: Processes | None = None) -> dict:
    processes = processes or Processes()
    def logger(log_path: Path):
        def log(line: str) -> None:
            with open(log_path, "a", encoding="utf-8") as out:
                out.write(line + "\n")
        return log

    def generate_song(params: dict, job_dir: Path, log_path: Path) -> list[str]:
        audio, extension, replay = yue.generate({k: v for k, v in params.items() if k != "title"}, logger(log_path))
        song = job_dir / "out" / f"song{extension}"
        song.parent.mkdir(parents=True, exist_ok=True)
        song.write_bytes(audio)
        if replay is not None:
            song.with_suffix(".json").write_bytes(replay)  # replay request: resubmit it through options to reproduce
            score = json.loads(replay).get("abc")
            if score:  # the score it played (cot full or melody): edit it and pass it back as abc
                (song.parent / "score.abc").write_text(score, "utf-8")
        return _relative(workspace, [song])

    def audio_to_abc(params: dict, job_dir: Path, log_path: Path) -> list[str]:
        score = job_dir / "out" / "score.abc"
        score.parent.mkdir(parents=True, exist_ok=True)
        score.write_text(yue.transcribe(Path(params["input"]), params["mode"] == "melody", logger(log_path)), "utf-8")
        return _relative(workspace, [score])

    def train_voice(params: dict, job_dir: Path, log_path: Path) -> list[str]:
        name = params["name"]
        logs_dir = workspace / "rvc-logs"
        env = {"APPLIO_LOGS_DIR": str(logs_dir)}  # keeps Applio's training output inside our workspace
        cores = str(min(os.cpu_count() or 1, 64))
        epochs = str(params["epochs"])
        steps = [
            ["preprocess", "--model-name", name, "--dataset-path", params["clips_dir"],
             "--sample-rate", RVC_SAMPLE_RATE, "--cpu-cores", cores],
            ["extract", "--model-name", name, "--sample-rate", RVC_SAMPLE_RATE, "--cpu-cores", cores, "--gpu", "0"],
            ["train", "--model-name", name, "--sample-rate", RVC_SAMPLE_RATE, "--total-epoch", epochs,
             "--save-every-epoch", str(min(int(epochs), 100)), "--save-only-latest", "--cleanup", "--gpu", "0"],
        ]
        for step in steps:
            run_engine(config, "applio", step, log_path, env, processes)
        weights = sorted((logs_dir / name).glob(f"{name}_*e_*s.pth"), key=lambda p: p.stat().st_mtime)
        _require_files(weights[-1:], "RVC training")
        _require_files([logs_dir / name / f"{name}.index"], "RVC index")
        model_dir = workspace / "models" / name
        model_dir.mkdir(parents=True, exist_ok=True)
        pth = Path(shutil.copy2(weights[-1], model_dir / f"{name}.pth"))
        index = Path(shutil.copy2(logs_dir / name / f"{name}.index", model_dir / f"{name}.index"))
        return _relative(workspace, [pth, index])

    def convert_voice(params: dict, job_dir: Path, log_path: Path) -> list[str]:
        model_dir = workspace / "models" / params["model"]
        output = job_dir / "out" / "converted.wav"
        output.parent.mkdir(parents=True, exist_ok=True)
        args = [
            "infer", "--input-path", params["input"], "--output-path", str(output),
            "--pth-path", str(model_dir / f"{params['model']}.pth"),
            "--index-path", str(model_dir / f"{params['model']}.index"),
            "--pitch", str(params["pitch_shift"]),
            # Applio's CLI options use hyphens; only sent when given, so Applio's defaults apply otherwise
            *(arg for key in ("f0_method", "index_rate", "protect") if key in params
              for arg in ("--" + key.replace("_", "-"), str(params[key]))),
        ]
        thred, floor, clean = params.get("rmvpe_thred", 0.03), params.get("f0_floor", 0.0), params.get("clean_f0", False)
        ceiling, fixes = params.get("f0_ceiling", 0.0), params.get("f0_octave_fixes") or []
        tuned = (thred, floor, clean, ceiling, fixes) != (0.03, 0.0, False, 0.0, [])
        command = require_engine(config, "applio")["command"]
        index = next((i for i, arg in enumerate(command) if arg.replace("\\", "/").endswith("core.py")), None)
        if index is None and tuned:
            raise RuntimeError("the convert_voice F0 options need the Applio command to run core.py")
        # Same Applio python, but our runner stands in for core.py ([python, runner, core.py, infer ...]): it caps CPU
        # threads, logs the torch device, and wraps RMVPE.get_f0 when F0 options are set.
        args = args if index is None else [F0_RUNNER, command[index], *args]
        threads = cpu_threads(config, params.get("cpu_threads"))
        env = {"MUSIC_SYNTH_CPU_THREADS": str(threads)}
        if threads > 0:
            env.update(dict.fromkeys(CPU_THREAD_ENV, str(threads)))
        if tuned:
            env.update({"MUSIC_SYNTH_RMVPE_THRED": str(thred), "MUSIC_SYNTH_F0_FLOOR": str(floor),
                   "MUSIC_SYNTH_CLEAN_F0": "1" if clean else "0", "MUSIC_SYNTH_F0_CEILING": str(ceiling),
                   "MUSIC_SYNTH_F0_OCTAVE_FIXES": json.dumps(fixes),
                   "MUSIC_SYNTH_OCTAVE_CLAMP_MAX_FRAMES": str(params.get("octave_clamp_max_frames", 80)),
                   "MUSIC_SYNTH_OCTAVE_CLAMP_CONTEXT_FRAMES": str(params.get("octave_clamp_context_frames", 60)),
                   "MUSIC_SYNTH_OCTAVE_CLAMP_SINGLE_SIDED": "0" if params.get("octave_clamp_single_sided") is False
                   else "1"})
        run_engine(config, "applio", args, log_path, env, processes, below_normal=True)
        return _relative(workspace, _require_files([output], "RVC conversion"))

    def separate_stems(params: dict, job_dir: Path, log_path: Path) -> list[str]:
        out_dir = job_dir / "out"
        name = params.get("splitter", "demucs")  # jobs queued before the splitter option were Demucs jobs
        label = "Demucs" if name == "demucs" else "audio-separator"
        if name == "demucs":
            args = ["-n", params["model"]] if params.get("model") else []
            args += ["--shifts", str(params["shifts"])] if params.get("shifts") is not None else []
            args = ["--two-stems=vocals", *args, "-o", str(out_dir), params["input"]]
        else:
            args = [params["input"], "-m", params.get("model") or SEPARATOR_MODEL,
                    "--mdxc_overlap", str(params.get("overlap", 2)),
                    "--model_file_dir", str(workspace / "separator-models"),  # downloaded on first use, kept
                    "--output_dir", str(out_dir), "--output_format", "WAV",
                    "--custom_output_names", json.dumps({"Vocals": "vocals", "Instrumental": "no_vocals"})]
        command = [*stem_command(config, name), *args]
        timeout = stem_timeout(config, name)
        with open(log_path, "ab") as log:
            log.write(f"$ {' '.join(command)}\n".encode())
            log.flush()
            proc = subprocess.Popen(
                command, cwd=(config.get("engines", {}).get(name) or {}).get("cwd"),
                env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # no console pop-ups on Windows
                start_new_session=os.name != "nt",
            )
            try:
                code = processes.wait(proc, timeout)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"{label} timed out after {timeout:.0f} s "
                                   f"(set {name.upper()}_TIMEOUT to change it)") from None
        if code != 0:
            tail = log_path.read_text("utf-8", errors="replace").splitlines()[-20:]
            raise RuntimeError(f"{label} exited with code {code}:\n" + "\n".join(tail))
        stems = [*out_dir.rglob("vocals.wav"), *out_dir.rglob("no_vocals.wav")]
        return _relative(workspace, _require_files(stems, label))

    def mix(params: dict, job_dir: Path, log_path: Path) -> list[str]:
        output = job_dir / "out" / "mix.wav"
        output.parent.mkdir(parents=True, exist_ok=True)
        gain = params["vocal_gain_db"]
        run_engine(config, "ffmpeg", [
            "-y", "-i", params["instrumental"], "-i", params["vocals"], "-filter_complex",
            f"[1:a]volume={gain}dB[v];[0:a][v]amix=inputs=2:duration=longest:normalize=0[out]",
            "-map", "[out]", str(output),
        ], log_path, processes=processes)
        return _relative(workspace, _require_files([output], "ffmpeg"))

    return {"generate_song": generate_song, "audio_to_abc": audio_to_abc, "train_voice": train_voice,
            "convert_voice": convert_voice, "separate_stems": separate_stems, "mix": mix}
