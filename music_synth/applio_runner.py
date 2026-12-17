"""Runs Applio's `core.py infer` with RMVPE's pitch curve adjusted, for convert_voice's rmvpe_thred / f0_floor /
clean_f0 options. Started as `<applio python> applio_runner.py <core.py> infer ...` from the Applio folder.

Applio's CLI has no option for RMVPE's threshold, and convert_voice leaves Applio untouched, so this wraps
RMVPE.get_f0 (rvc/lib/predictors/f0.py), which the inference pipeline calls as get_f0(x, filter_radius=0.03) and which
passes filter_radius on as infer_from_audio(audio, thred=...). Settings come in the MUSIC_SYNTH_* env vars."""

import os
import runpy
import sys
from pathlib import Path

import numpy as np


def clamp_octave_islands(f0):
    """Snap short (+/-1 octave) RMVPE flips back to the octave of the voiced context around them (in place)."""
    n = len(f0)
    # segment boundaries: octave jumps between voiced frames, and the edges of voiced runs
    cuts = [i for i in range(1, n) if (f0[i] > 0) != (f0[i - 1] > 0)
            or (f0[i] > 0 and abs(np.log2(f0[i] / f0[i - 1])) > 0.8)]
    for a, b in zip([0, *cuts], [*cuts, n]):
        island = f0[a:b]
        if b - a > 50 or not island[0] > 0:
            continue  # unvoiced, or longer than ~500 ms
        before = f0[max(0, a - 20):a]
        after = f0[b:b + 20]
        before, after = before[before > 0][-10:], after[after > 0][:10]
        if len(before) < 5 or len(after) < 5:
            continue  # needs voiced context on both sides
        before_med, after_med = np.median(before), np.median(after)
        if not 1 / 1.3 <= before_med / after_med <= 1.3:
            continue  # a sustained leap: the context stays at the new octave
        ratio = np.median(island) / np.median(np.concatenate([before, after]))
        if 1.75 <= ratio <= 2.25:
            f0[a:b] /= 2
        elif 0.44 <= ratio <= 0.57:
            f0[a:b] *= 2


def clean_f0_curve(f0, f0_floor: float = 0.0):
    """Clean an RMVPE F0 curve (Hz per frame, 0 = unvoiced); returns a new array."""
    f0 = np.array(f0, dtype=np.float64)
    f0[~np.isfinite(f0) | (f0 < f0_floor)] = 0.0
    voiced = np.concatenate(([False], f0 > 0, [False])).astype(np.int8)
    edges = np.diff(voiced)
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if end - start <= 3:  # isolated short blip
            f0[start:end] = 0.0
            continue
        if end - start < 6:
            continue
        anchor = np.median(f0[max(start, end - 8):end - 4])
        k = end
        while k > end - 5 and k > start and (f0[k - 1] < anchor * 0.67 or f0[k - 1] > anchor * 1.6):
            k -= 1  # phrase-end plunge or jump
        f0[k:end] = 0.0
    clamp_octave_islands(f0)
    src = f0.copy()  # median from one snapshot, so fixes don't cascade
    inner = (src[:-2] > 0) & (src[1:-1] > 0) & (src[2:] > 0)
    f0[1:-1][inner] = np.median([src[:-2], src[1:-1], src[2:]], axis=0)[inner]
    return f0


def patch_rmvpe(rmvpe_cls, thred: float, clean: bool, f0_floor: float) -> None:
    original = rmvpe_cls.get_f0

    def get_f0(self, x, filter_radius=0.03):
        f0 = original(self, x, filter_radius=thred)
        return clean_f0_curve(f0, f0_floor) if clean else f0

    rmvpe_cls.get_f0 = get_f0


def main() -> None:
    core = Path(sys.argv[1]).resolve()
    here = str(Path(__file__).resolve().parent)
    if here in sys.path:
        sys.path.remove(here)  # don't shadow Applio modules with music_synth's
    for folder in (os.getcwd(), str(core.parent)):  # as core.py puts itself on sys.path
        if folder not in sys.path:
            sys.path.append(folder)
    thred = float(os.environ.get("MUSIC_SYNTH_RMVPE_THRED", 0.03))
    f0_floor = float(os.environ.get("MUSIC_SYNTH_F0_FLOOR", 0.0))
    if (Path.cwd() / "rvc").is_dir() or (core.parent / "rvc").is_dir():
        from rvc.lib.predictors.f0 import RMVPE  # Applio's own module, in Applio's environment
        patch_rmvpe(RMVPE, thred, os.environ.get("MUSIC_SYNTH_CLEAN_F0") == "1" or f0_floor > 0, f0_floor)
    sys.argv = [str(core), *sys.argv[2:]]
    runpy.run_path(str(core), run_name="__main__")


if __name__ == "__main__":
    main()
