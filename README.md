# mcp-music-synth

A standalone MCP server that lets an agent write songs with [YuE2](https://github.com/ServeurpersoCom/yue2.cpp), and, when those tools are installed, train and swap voices (RVC via Applio), split stems (BS-Roformer via audio-separator, or Demucs) and mix (ffmpeg) on a local GPU. It works with any MCP client.

| Tool                                                          | Does                                          | Engine         |
| ------------------------------------------------------------- | --------------------------------------------- | -------------- |
| `generate_song(style, lyrics, duration, seed?, options?, title?, abc?, cot?, adapter?)` | style tags + lyrics (+ an ABC score) → MP3 or WAV song | YuE2 |
| `generate_songs(songs)`                                       | queue several songs at once, returns job_ids  | YuE2           |
| `audio_to_abc(input, mode?)`                                  | song (workspace path or song job_id) → `score.abc` (`mode` `full` or `melody`) | SheetSage2 in YuE2 |
| `train_voice(name, clips_dir, epochs?)`                       | clips → `models/<name>/<name>.pth` + `.index` | RVC via Applio |
| `convert_voice(input, model, pitch_shift?, f0_method?, index_rate?, protect?, rmvpe_thred?, f0_floor?, clean_f0?, octave_clamp_max_frames?, octave_clamp_context_frames?, octave_clamp_single_sided?, f0_ceiling?, f0_octave_fixes?)` | vocal track → that voice | RVC via Applio |
| `separate_stems(input, splitter?, model?, overlap?, shifts?)` | song (workspace path or song job_id) → `vocals.wav` + `no_vocals.wav` | audio-separator (BS-Roformer) or Demucs |
| `mix(vocals, instrumental, vocal_gain_db?)`                   | vocal over instrumental                       | ffmpeg         |
| `put_file(name, content_base64)`                              | upload an input, returns its path             | —              |
| `job_status(job_id)`                                          | state, outputs, log tail                      | —              |
| `cancel_job(job_id)`                                          | stop a queued or running job (`canceled`)     | —              |
| `get_file(path)`                                              | download URL (HTTP mode) or base64            | —              |

`convert_voice` pitch options: `f0_method`, `index_rate` and `protect` are passed to Applio's `infer`. `rmvpe_thred`
(default 0.03) is RMVPE's voicing threshold, `f0_floor` (Hz, default 0) and `clean_f0` (default false) clean RMVPE's
pitch curve before synthesis: values that are not finite or below `f0_floor` become unvoiced, voiced blips of 3 frames
or less are dropped, up to 5 frames at the end of a phrase that plunge or jump by about 7 semitones are trimmed, and
single-frame jumps are median-filtered, and short octave flips (up to `octave_clamp_max_frames`, default 80 frames;
0 turns this clamp off) are snapped back to the octave of the voiced context around them. The clamp looks
`octave_clamp_context_frames` (default 60) frames to each side. With `octave_clamp_single_sided` (default true), a flip
with voiced context on only one side, such as next to a breath or silence, is snapped too, but only when that side is
backed by more voiced frames at its own octave further on; otherwise it is left for `f0_octave_fixes`.
`f0_floor` above 0 also turns the cleanup on. `f0_ceiling` (Hz, default 0 = off) makes values above it unvoiced.
`f0_octave_fixes` is a list of `[start_s, end_s, factor]`: voiced frames from `start_s` up to `end_s` (seconds, 100
frames per second) are multiplied by `factor` (0.25 to 4). The order is cleanup (including the octave clamp), then
`f0_octave_fixes`, so the clamp cannot undo a manual fix; a fixed frame above `f0_ceiling` becomes unvoiced.
`f0_ceiling` and `f0_octave_fixes` also apply when the cleanup is off. All of these only affect RMVPE. Each pitch
extraction through the runner logs one line to the job log, e.g.
`[f0] cleanup on, clamped 1 island(s) (25 frames), manual fixes applied: 0/0`. When fixes are given, the line ends with the padding offset Applio adds before the input, e.g. `(offset 1.00 s)`; fix times are on the input file's timeline.
music-synth runs a small runner (`music_synth/applio_runner.py`) with Applio's Python that runs `core.py infer`,
and wraps Applio's `RMVPE.get_f0` when one of the pitch options above is set.

`convert_voice` keeps the desktop responsive while Applio runs. On Windows the Applio process starts at below-normal
priority. Its CPU threads are capped at `cpu_threads`: the `convert_voice` option, else `MUSIC_SYNTH_CPU_THREADS`, else
`[engines.applio] cpu_threads`, else half the logical cores (at least 1). `0` means no cap. A cap sets
`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS` for Applio, calls
`torch.set_num_threads` and `faiss.omp_set_num_threads` in the runner, and on Windows limits the process to that many
CPU cores. The runner also writes one line to the job log saying whether PyTorch sees CUDA, e.g.
`[device] cuda=True device=NVIDIA GeForce RTX 3060 count=1 torch=2.5.1`.

The engine tools return a `job_id` at once. When a job ends, the server also sends an MCP `notifications/message` (logger `music-synth`, data: `job_id`, `state`, `outputs`, `error`, `warning`, `copied_to`) to the clients connected so far (a client that has called a tool); clients that ignore notifications can poll `job_status`, whose `log_tail` is a list of lines. One worker runs jobs one after another in the order they were queued, so jobs never fight over GPU memory, and a job that fails does not stop the next ones. `generate_songs` queues a list of song requests (each with the same fields as `generate_song`) in one call; if any song in the list is invalid, nothing is queued. Jobs live in `<workspace>/jobs.sqlite3`: `cancel_job` drops a queued job, cancels a running song in YuE2 (`POST /job?id=N&cancel=1`; if that fails, yue-server is stopped and, with autostart, started again) and kills the whole process tree of a running stem, voice or mix job. A song that times out is canceled in YuE2 the same way. Jobs still queued when the server stops are picked up again when it starts, and a job that was running comes back as `error: interrupted`. All paths are relative to the workspace, and anything outside it is rejected.

## Install and run

Needs Python 3.11+.

```bash
uvx --from git+https://github.com/totszwai/mcp-music-synth mcp-music-synth      # run without installing
pip install git+https://github.com/totszwai/mcp-music-synth && mcp-music-synth  # or install it
```

`python -m music_synth` does the same as `mcp-music-synth`. By default it speaks MCP over stdio; `--http HOST[:PORT]` serves streamable HTTP at `/mcp` instead (no auth, so don't bind it to a public interface).

## Connect a client

Environment variables configure it (see [Settings](#settings)); `config.toml` is optional.

**Generic MCP clients** (Claude Desktop, Cursor and others), in their MCP config JSON:

```json
{
  "mcpServers": {
    "music-synth": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/totszwai/mcp-music-synth", "mcp-music-synth"],
      "env": {
        "YUE2_URL": "http://127.0.0.1:8087",
        "OUTPUT_DIR": "C:/Users/you/Music/songs"
      }
    }
  }
}
```

If `uvx` isn't on the client's PATH, use its full path, or `pip install` the package and set `"command": "mcp-music-synth"` with `"args": []`.

**[mcpserve](https://github.com/totszwai/mcpserve)** (a sibling project), in its `config.toml`:

```toml
[[mcp]]
name = "music-synth"
command = "uvx"
args = ["--from", "git+https://github.com/totszwai/mcp-music-synth", "mcp-music-synth"]
env = { YUE2_URL = "http://127.0.0.1:8087", OUTPUT_DIR = "C:/Users/you/Music/songs" }
```

With Applio configured through the environment, using single-quoted Windows paths:

```toml
env = { YUE2_DIR = 'C:/AI/yue2.cpp', YUE2_AUTOSTART = 'true', OUTPUT_DIR = 'C:/Users/you/Music/songs', APPLIO_DIR = 'C:/AI/Applio' }
```

## Settings

Each setting is read in this order: the environment variable, then `config.toml`, then the default.

| Environment variable | `config.toml`      | Default                 |
| -------------------- | ------------------- | ----------------------- |
| `YUE2_DIR`           | `[yue2] dir`        | none                    |
| `YUE2_AUTOSTART`     | `[yue2] autostart`  | `false`                 |
| `YUE2_URL`           | `[yue2] url`        | `http://127.0.0.1:8087` |
| `YUE2_ARGS`          | `[yue2] args`       | the model flags of the YuE2 README |
| `OUTPUT_DIR`         | `output_dir`        | none (workspace only)   |
| `YUE2_CPU_CAP`       | `[yue2] cpu_cap`    | `80`                    |
| `YUE2_JOB_TIMEOUT`   | `[yue2] job_timeout` | 1 hour, or 60 s per second of requested audio if longer (150 s song: 2.5 h) |
| `DEMUCS_CMD`         | `[engines.demucs] command` | `uvx --python 3.11 --from demucs --with numpy demucs` |
| `DEMUCS_TIMEOUT`     | `[engines.demucs] timeout` | `1800` (30 min) |
| `SEPARATOR_CMD`      | `[engines.separator] command` | `uvx --python 3.11 --from audio-separator[cpu]==0.49.1 audio-separator` |
| `SEPARATOR_TIMEOUT`  | `[engines.separator] timeout` | `7200` (2 h) |
| `APPLIO_DIR`         | `[engines.applio] command` and `cwd` | none |
| `MUSIC_SYNTH_CPU_THREADS` | `[engines.applio] cpu_threads` | half the logical cores (`0` = no cap) |
| `APPLIO_CMD`         | `[engines.applio] command` | derived from `APPLIO_DIR` |

- **YuE2 folder** (`YUE2_DIR`): where yue2.cpp is built. Only needed for autostart.
- **Start YuE2 automatically** (`YUE2_AUTOSTART`, `true`, `1`, `yes` or `on`): run `build/Release/yue-server.exe` (`build/yue-server` elsewhere) from the YuE2 folder with `--host 127.0.0.1 --port <port of YUE2_URL>` plus `YUE2_ARGS`, and stop it when this server exits. It never starts a second server if one already answers. Otherwise start `yue-server` yourself.
- **YuE2 server address** (`YUE2_URL`): where the YuE2 server listens.
- **YuE2 extra arguments** (`YUE2_ARGS`): command-line flags for yue-server, relative to the YuE2 folder (models, adapters, `--device`).
- **YuE2 CPU cap** (`YUE2_CPU_CAP`, percent, Windows only): the autostarted yue-server runs at below-normal priority, so the desktop goes first, and may use at most this share of the CPU. `0` or `100` turns the cap off; the priority stays below normal. A yue-server you start yourself is not affected.
- **Song time limit** (`YUE2_JOB_TIMEOUT`, seconds): how long one song (or transcription) may run before it fails with `YuE2 job timed out`. Unset, it is the larger of 3600 and 60 × the song's `duration` (with `abc`, the duration taken from the score); a value here applies to every song.
- **Applio folder** (`APPLIO_DIR`): the folder of an Applio clone installed with `run-install.bat`. It runs `<folder>/env/python.exe <folder>/core.py` (`<folder>/.venv/bin/python` on Linux/macOS, where `run-install.sh` makes a `.venv`) from that folder.
- **Applio command** (`APPLIO_CMD`, optional): replaces the Applio command, split like `DEMUCS_CMD`.
- **Demucs command** (`DEMUCS_CMD`): the base command that `separate_stems` runs; it adds `--two-stems=vocals -o <job out folder> <song>`. The default runs Demucs through `uvx` in its own Python 3.11 environment, so nothing needs to be installed by hand (`--with numpy` because Demucs imports numpy but does not declare it). The first run downloads Demucs, PyTorch and the model (a few GB). `uvx` must be on the server's PATH, or give its full path here.
- **Demucs time limit** (`DEMUCS_TIMEOUT`, seconds): how long one stem job may run before it fails with `Demucs timed out`.
- **audio-separator command** (`SEPARATOR_CMD`): the base command for `separate_stems` with `splitter` `roformer` (the default); it adds `<song> -m <model> --mdxc_overlap <overlap> --model_file_dir <workspace>/separator-models --output_dir <job out folder> --output_format WAV --custom_output_names ...`. The default runs [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) 0.49.1 through `uvx` on the CPU; the first run downloads it, PyTorch and the model (about 640 MB, kept in `<workspace>/separator-models`). It needs `ffmpeg` on PATH.
- **audio-separator time limit** (`SEPARATOR_TIMEOUT`, seconds): BS-Roformer at `overlap` 2 takes about 30 minutes for a 3 to 4 minute song on a desktop CPU.
- **Output folder** (`OUTPUT_DIR`): each finished job's output files are copied there as `<job id>-<title>.<ext>`, or `<job id>-<file name>.<ext>` without a title (`title` only names this copy). A song's `song.json` replay request and `score.abc` are copied next to it. Network shares such as `\\server\share` work if the account running the server can write to them. The local copy in the workspace always stays; `job_status` lists the copies in `copied_to` (each copy is also logged in the job log). The folder must be an absolute path (a Windows share needs two leading backslashes, `\\server\share`, or forward slashes `//server/share`). If the copy fails, the job is still `done` and `job_status` shows a `warning` and the job log says why.

**Config and workspace location.** `config.toml` is read from, in order: `--config PATH`, `$MUSIC_SYNTH_CONFIG`, then `config.toml` in the user config folder:

- Windows: `%APPDATA%\music-synth\config.toml`
- Linux/macOS: `$XDG_CONFIG_HOME/music-synth/config.toml`, else `~/.config/music-synth/config.toml`

A missing file is fine. Copy [`config.example.toml`](config.example.toml) there and edit it to configure the RVC, Demucs and ffmpeg engines. The **workspace** (inputs, job outputs, trained voice models, the job database, `yue2.log`) is `workspace/` next to that `config.toml`, unless `workspace = "..."` in `config.toml` or `$MUSIC_SYNTH_WORKSPACE` says otherwise (a relative value is relative to `config.toml`). Nothing is written into the installed package.

## YuE2 setup

Build [yue2.cpp](https://github.com/ServeurpersoCom/yue2.cpp) and download its models yourself; they are not included. The server talks to its `yue-server` over HTTP (`POST /synth`, then polls `/job`) and saves the first track as `jobs/<id>/out/song.mp3`.

- `style`: comma-separated tags (`upbeat j-pop, female vocal, 128 bpm`); `lyrics` may use `[verse]` / `[chorus]` tags.
- Optional `seed` sets YuE2's acoustic seed. Optional `options` is merged into YuE2's [request JSON](https://github.com/ServeurpersoCom/yue2.cpp/blob/master/docs/ARCHITECTURE.md#request-json-reference) for any other field (`lm_seed`, `steps`, `cfg_scale`, `output_format`, `adapters`, …); `style`, `lyrics`, `duration` and `seed` win over `options`. With `output_format` `wav16`, `wav24` or `wav32` the song is saved as `song.wav`.
- YuE2's replay request for the song is saved next to it as `song.json` (pass it as `options` to reproduce the song), and `job_status` reports the `seed` and `lm_seed` it used.
- `cot` is YuE2's planning mode: `full` (default, a chord-annotated ABC score), `melody` (melody only) or `off` (no score). With `full` or `melody`, the score the song played is saved next to it as `score.abc`, copied to the output folder with the song, and shown as `score` in `job_status`.
- `abc` makes YuE2 play a given ABC score instead of writing one: the score text, or a workspace path such as `jobs/<id>/out/score.abc`. This keeps a melody across re-renders and lengths. `duration` then becomes at least the score's playing time (bars × meter ÷ the `Q:` tempo, longest voice) plus 10% and 2 s, capped at 600, so the song is not cut mid-chorus; it may be left out. Use a `melody` score with `cot` `melody` and a `full` one with `cot` `full`.
- `audio_to_abc` transcribes a recording, or a finished song job by its job_id, into `jobs/<id>/out/score.abc` with SheetSage2, run by yue-server (`POST /transcribe`). `mode` `full` (default) keeps the chord symbols, `melody` only the vocal and instrumental melody. It needs `--transcriber models/SheetSage2-Q8_0.gguf` in `YUE2_ARGS` (in the default) and the MERT audio encoder `MERT-v2-FullSong-Q8_0.gguf` in the same `models/` folder; both are on the YuE2 GGUF Hugging Face page and load only while transcribing. To re-render a song at full length: `audio_to_abc(input=<song job_id>, mode="melody")`, then `generate_song(style, lyrics, abc="jobs/<that job_id>/out/score.abc", cot="melody")`.
- `adapter` names a LoRA in yue-server's `--adapters` folder (a `.safetensors` file, or a folder with `adapter_config.json`) at strength 1; use `options.adapters` (`[{"name": ..., "scale": ...}]`) for another strength or several. yue2.cpp skips LoKr and DoRA files.

> **Warning:** YuE2's `server.cmd` binds `yue-server` to `0.0.0.0` with no authentication, so anyone who can reach that port can use it. Prefer starting it yourself with `--host 127.0.0.1`, or use this server's autostart, which binds to `127.0.0.1`.

The first song is slow while the models load; the YuE2 server's output goes to `<workspace>/yue2.log`. If a song's prompt (lyrics, tags and score) plus its duration does not fit YuE2's context, the job fails with `Song too long for YuE2` and the longest duration that fits; this is read from `yue2.log`, so it only works when music-synth started the YuE2 server (autostart).

## Optional engines (RVC, Demucs, ffmpeg)

Each has its own environment because Applio and Demucs need different torch versions. An engine that isn't configured only fails its own tool, with a message saying what to fix.

- **Applio** (RVC): run `run-install.bat` from a clone of https://github.com/IAHispano/Applio, then `env\python.exe core.py prerequisites`. Set `APPLIO_DIR` to the clone's folder, or point `[engines.applio]` in `config.toml` at `env/python.exe` + `core.py`.
- **Demucs** (stems): works out of the box through `uvx` (see `DEMUCS_CMD`). To use your own install instead, make a venv, `pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128` then `pip install demucs`, and point `[engines.demucs]` at it.
- **audio-separator** (stems, the default splitter): works out of the box on the CPU through `uvx` (see `SEPARATOR_CMD`). With an NVIDIA GPU use `audio-separator[gpu]` in `SEPARATOR_CMD`. On a Windows AMD or Intel GPU, audio-separator's DirectML support is experimental: it runs Roformer models on the CPU anyway unless `AUDIO_SEPARATOR_FORCE_DML_MDXC=1` is set, which often fails with `DML allocator out of memory`. To try it, set `SEPARATOR_CMD` to `uvx --python 3.11 --from audio-separator[dml]==0.49.1 audio-separator --use_directml` and `AUDIO_SEPARATOR_FORCE_DML_MDXC=1` in the server's environment.
- **ffmpeg**: `winget install Gyan.FFmpeg` (Windows) so `ffmpeg` is on PATH; `[engines.ffmpeg] command = ["ffmpeg"]`.

## Tests

No GPU needed; fake engines and a fake YuE2 server stand in for the real ones:

```
pip install -r requirements-dev.txt
python -m pytest
```

## Releases

[release-please](https://github.com/googleapis/release-please) handles versions. After each merge to `main`, it opens or updates a release PR that bumps the version in `pyproject.toml` and updates `CHANGELOG.md`, based on the merged PR titles: `fix:` bumps the patch number, `feat:` bumps the minor number, and `feat!:` or a `BREAKING CHANGE:` footer bumps the major number (the minor number while the version is below 1.0.0). Merging that release PR creates the `vX.Y.Z` tag and the GitHub release. Because PRs are squash-merged, give each PR a conventional-commit title; the `pr-title` check flags titles that aren't.

## License

MIT, see [LICENSE](LICENSE).
