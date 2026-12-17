"""Stand-in for Applio, Demucs, audio-separator and ffmpeg: writes a short silent wav where the real engine would."""

import json
import os
import sys
import wave
from pathlib import Path


def write_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(b"\0\0" * 800)


engine, args = sys.argv[1], sys.argv[2:]
if engine == "infer":  # started by music_synth/applio_runner.py (convert_voice F0 options) as <core.py> infer ...
    engine, args = "applio", sys.argv[1:]
    settings = {k: v for k, v in os.environ.items() if k.startswith(("MUSIC_SYNTH_RMVPE", "MUSIC_SYNTH_F0", "MUSIC_SYNTH_CLEAN"))}
    print(f"runner core {Path(sys.argv[0]).name} {settings}")
print(f"fake {engine} {args} cwd {os.getcwd()}")
if engine == "applio" and args[0] == "train":
    name = args[args.index("--model-name") + 1]
    model_dir = Path(os.environ["APPLIO_LOGS_DIR"]) / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / f"{name}_10e_100s.pth").write_bytes(b"pth")
    (model_dir / f"{name}.index").write_bytes(b"index")
elif engine == "applio" and args[0] == "infer":
    write_wav(Path(args[args.index("--output-path") + 1]))
elif engine == "demucs":
    stem_dir = Path(args[args.index("-o") + 1]) / "htdemucs" / Path(args[-1]).stem
    write_wav(stem_dir / "vocals.wav")
    write_wav(stem_dir / "no_vocals.wav")
elif engine == "separator":  # audio-separator with --custom_output_names, as the server calls it
    names = json.loads(args[args.index("--custom_output_names") + 1])
    for name in names.values():
        write_wav(Path(args[args.index("--output_dir") + 1]) / f"{name}.wav")
elif engine == "ffmpeg":
    write_wav(Path(args[-1]))
