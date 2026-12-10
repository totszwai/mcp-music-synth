"""Engine runners. Applio, Demucs and ffmpeg are subprocesses (the first two in their own venv, since their torch
versions conflict); songs come from the YuE2 HTTP server."""

import os
import shutil
import subprocess
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from .yue2 import Yue2

RVC_SAMPLE_RATE = "40000"


def require_engine(config: dict, name: str) -> dict:
    """Return the engine's config, or raise a clear error if it is not set up."""
    engine = config.get("engines", {}).get(name) or {}
    command = engine.get("command") or []
    if not command:
        raise ToolError(f"engine '{name}' is not configured: set [engines.{name}] command in config.toml")
    if not (Path(command[0]).is_file() or shutil.which(command[0])):
        raise ToolError(f"engine '{name}' not found: {command[0]} (check [engines.{name}] in config.toml)")
    return engine


def run_engine(config: dict, name: str, args: list[str], log_path: Path, env: dict | None = None) -> None:
    engine = require_engine(config, name)
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **(env or {})}
    with open(log_path, "ab") as log:
        log.write(f"$ {name} {' '.join(args)}\n".encode())
        log.flush()
        result = subprocess.run(
            [*engine["command"], *args], cwd=engine.get("cwd"), env=child_env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # no console pop-ups on Windows
        )
    if result.returncode != 0:
        raise RuntimeError(f"{name} exited with code {result.returncode}; see log_tail")


def _relative(workspace: Path, paths: list[Path]) -> list[str]:
    return [path.resolve().relative_to(workspace).as_posix() for path in paths]


def _require_files(paths: list[Path], what: str) -> list[Path]:
    # Applio's CLI prints failures and still exits 0, so the files are the only reliable signal.
    if not paths or not all(path.is_file() for path in paths):
        raise RuntimeError(f"{what} produced no output; see log_tail")
    return paths


def make_runners(config: dict, workspace: Path, yue: Yue2) -> dict:
    def generate_song(params: dict, job_dir: Path, log_path: Path) -> list[str]:
        def log(line: str) -> None:
            with open(log_path, "a", encoding="utf-8") as out:
                out.write(line + "\n")

        audio, extension, replay = yue.generate({k: v for k, v in params.items() if k != "title"}, log)
        song = job_dir / "out" / f"song{extension}"
        song.parent.mkdir(parents=True, exist_ok=True)
        song.write_bytes(audio)
        if replay is not None:
            song.with_suffix(".json").write_bytes(replay)  # replay request: resubmit it through options to reproduce
        return _relative(workspace, [song])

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
            run_engine(config, "applio", step, log_path, env)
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
        run_engine(config, "applio", [
            "infer", "--input-path", params["input"], "--output-path", str(output),
            "--pth-path", str(model_dir / f"{params['model']}.pth"),
            "--index-path", str(model_dir / f"{params['model']}.index"),
            "--pitch", str(params["pitch_shift"]),
        ], log_path)
        return _relative(workspace, _require_files([output], "RVC conversion"))

    def separate_stems(params: dict, job_dir: Path, log_path: Path) -> list[str]:
        out_dir = job_dir / "out"
        run_engine(config, "demucs", ["--two-stems=vocals", "-o", str(out_dir), params["input"]], log_path)
        stems = [*out_dir.rglob("vocals.wav"), *out_dir.rglob("no_vocals.wav")]
        return _relative(workspace, _require_files(stems, "Demucs"))

    def mix(params: dict, job_dir: Path, log_path: Path) -> list[str]:
        output = job_dir / "out" / "mix.wav"
        output.parent.mkdir(parents=True, exist_ok=True)
        gain = params["vocal_gain_db"]
        run_engine(config, "ffmpeg", [
            "-y", "-i", params["instrumental"], "-i", params["vocals"], "-filter_complex",
            f"[1:a]volume={gain}dB[v];[0:a][v]amix=inputs=2:duration=longest:normalize=0[out]",
            "-map", "[out]", str(output),
        ], log_path)
        return _relative(workspace, _require_files([output], "ffmpeg"))

    return {"generate_song": generate_song, "train_voice": train_voice, "convert_voice": convert_voice,
            "separate_stems": separate_stems, "mix": mix}
