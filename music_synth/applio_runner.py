"""Runs Applio's `core.py infer` for convert_voice: caps its CPU threads (MUSIC_SYNTH_CPU_THREADS), logs the torch
device, and adjusts RMVPE's pitch curve for convert_voice's rmvpe_thred / f0_floor / clean_f0 / f0_ceiling /
f0_octave_fixes options. Started as `<applio python> applio_runner.py <core.py> infer ...` from
the Applio folder.

Applio's CLI has no option for RMVPE's threshold, and convert_voice leaves Applio untouched, so this wraps
RMVPE.get_f0 (rvc/lib/predictors/f0.py), which the inference pipeline calls as get_f0(x, filter_radius=0.03) and which
passes filter_radius on as infer_from_audio(audio, thred=...). Settings come in the MUSIC_SYNTH_* env vars."""

import json
import math
import os
import runpy
import sys
from pathlib import Path

import numpy as np

FPS = 100  # RMVPE frames: 16 kHz audio, hop 160
F0_ENV = ("MUSIC_SYNTH_RMVPE_THRED", "MUSIC_SYNTH_F0_FLOOR", "MUSIC_SYNTH_CLEAN_F0", "MUSIC_SYNTH_F0_CEILING",
          "MUSIC_SYNTH_F0_OCTAVE_FIXES", "MUSIC_SYNTH_OCTAVE_CLAMP_MAX_FRAMES", "MUSIC_SYNTH_OCTAVE_CLAMP_CONTEXT_FRAMES",
          "MUSIC_SYNTH_OCTAVE_CLAMP_SINGLE_SIDED")


def limit_cpu_threads() -> None:
    """Cap torch/faiss threads and, on Windows, the CPU affinity to MUSIC_SYNTH_CPU_THREADS (default half the logical
    cores, 0 = uncapped). Never raises: a failed cap only prints a warning."""
    raw = os.environ.get("MUSIC_SYNTH_CPU_THREADS", "").strip()
    try:
        threads = int(raw) if raw else max(1, (os.cpu_count() or 2) // 2)
    except ValueError:
        print(f"[cpu] ignoring MUSIC_SYNTH_CPU_THREADS={raw!r}", flush=True)
        return
    if threads <= 0:
        return
    for name in ("torch", "faiss"):
        try:
            module = __import__(name)
            (module.set_num_threads if name == "torch" else module.omp_set_num_threads)(threads)
        except Exception:  # missing or broken optional library
            pass
    if sys.platform != "win32":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        process = kernel32.GetCurrentProcess()
        allowed = (1 << min(os.cpu_count() or threads, 8 * ctypes.sizeof(ctypes.c_size_t))) - 1
        current = ctypes.c_size_t()
        if kernel32.GetProcessAffinityMask(ctypes.c_void_p(process), ctypes.byref(current), ctypes.byref(ctypes.c_size_t())):
            allowed &= current.value
        mask = 0
        for bit in (1 << i for i in range(allowed.bit_length())):  # the first `threads` cores this process may use
            if allowed & bit and mask.bit_count() < threads:
                mask |= bit
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel32.SetProcessAffinityMask(ctypes.c_void_p(process), mask):
            raise OSError(f"SetProcessAffinityMask failed ({ctypes.get_last_error()})")
    except Exception as err:
        print(f"[cpu] could not set CPU affinity: {err}", flush=True)


def log_device() -> None:
    """One line saying whether PyTorch sees CUDA, e.g. [device] cuda=True device=... count=1 torch=2.x."""
    try:
        import torch
        cuda = torch.cuda.is_available()
        device = torch.cuda.get_device_name(0) if cuda else "cpu"
        print(f"[device] cuda={cuda} device={device} count={torch.cuda.device_count()} torch={torch.__version__}",
              flush=True)
    except Exception as err:
        print(f"[device] cuda=False device=unknown ({type(err).__name__}: {err})", flush=True)


def clamp_octave_islands(f0, max_frames: int = 80, context_frames: int = 60, single_sided: bool = True):
    """Snap short (+/-1 octave) RMVPE flips back to the octave of the voiced context around them (in place).
    Returns (islands clamped, frames clamped). max_frames 0 disables the clamp. With single_sided, an island whose
    context window holds voiced frames on only one side is judged against that side alone, if that side is backed by
    more voiced frames beyond it."""
    islands = frames = 0
    if max_frames <= 0:
        return islands, frames
    n = len(f0)
    keep = max(1, context_frames // 2)  # nearest voiced frames used per side (10 of 20 before)
    need = min(5, keep)
    # segments: runs of voiced frames, split where the pitch jumps by more than ~0.8 octave
    cuts = [0, *(i for i in range(1, n) if (f0[i] > 0) != (f0[i - 1] > 0)
                 or (f0[i] > 0 and abs(np.log2(f0[i] / f0[i - 1])) > 0.8)), n]
    segments = []  # [start, end, factor, decided from one side only]
    for a, b in zip(cuts, cuts[1:]):
        if segments and f0[a] > 0 and f0[segments[-1][0]] > 0 and segments[-1][1] == a \
                and abs(np.log2(np.median(f0[a:b]) / np.median(f0[segments[-1][0]:a]))) <= 0.4:
            segments[-1][1] = b  # same pitch: a wobble across the 0.8 cut is not a new segment
        else:
            segments.append([a, b, 1, False])

    def context(lo, hi, last):
        """Nearest voiced frames in [lo, hi) (the last ones, or the first ones), and their segment index."""
        idx = [i for i in range(max(lo, 0), min(hi, n)) if f0[i] > 0]
        idx = idx[-keep:] if last else idx[:keep]
        k = next((k for k, (a, b, *_) in enumerate(segments) if idx and a <= (idx[-1] if last else idx[0]) < b), None)
        return f0[idx], k

    for k, (a, b, _, _) in enumerate(segments):
        if b - a > max_frames or not f0[a] > 0:
            continue  # unvoiced, or too long
        before, kb = context(a - context_frames, a, True)
        after, ka = context(b, b + context_frames, False)
        sides = [(side, j) for side, j in ((before, kb), (after, ka)) if len(side) >= need]
        if len(sides) == 2:
            if not 1 / 1.3 <= np.median(before) / np.median(after) <= 1.3:
                continue  # a sustained leap: the context stays at the new octave
        elif single_sided and sides:
            # one side only: trust that side only if it is backed by more voiced frames beyond it, at its own
            # octave. Otherwise (e.g. a short correct note between silence and a longer flip) it is a guess.
            side, j = sides[0]
            ra, rb = segments[j][:2]
            segments[k][3] = True
            side = f0[ra:rb]  # that segment alone: the window may also reach voiced frames of another octave
            sides = [(side, j)]
            # ...and only if, looking on past that side (across gaps), the pitch does not move to another octave:
            # otherwise that side may be the flipped part, e.g. a flip split by a gap
            step = -1 if rb <= a else 1
            m, backed = j + step, False
            while 0 <= m < len(segments) and (segments[m][1] > ra - context_frames if step < 0
                                              else segments[m][0] < rb + context_frames):
                if f0[segments[m][0]] > 0:
                    backed = True
                    if abs(np.log2(np.median(f0[segments[m][0]:segments[m][1]]) / np.median(side))) > 0.4:
                        backed = False
                        break
                m += step
            if not backed:
                continue
        else:
            continue  # needs voiced context on both sides
        ratio = np.median(f0[a:b]) / np.median(np.concatenate([side for side, _ in sides]))
        if 1.75 <= ratio <= 2.25:
            segments[k][2] = 0.5
        elif 0.44 <= ratio <= 0.57:
            segments[k][2] = 2
        else:
            continue
        islands, frames = islands + 1, frames + b - a
    # a one-sided decision that conflicts with its neighbour's (each would move toward the other) is a guess: drop it
    for k, (a, b, factor, one_sided) in enumerate(segments):
        for j in (k - 1, k + 1):
            if one_sided and factor != 1 and 0 <= j < len(segments) and segments[j][2] == 1 / factor:
                segments[k][2] = 1
                islands, frames = islands - 1, frames - (b - a)
    for a, b, factor, _ in segments:
        f0[a:b] *= factor
    return islands, frames


def clean_f0_curve(f0, f0_floor: float = 0.0, f0_ceiling: float = 0.0, max_frames: int = 80,
                   context_frames: int = 60, single_sided: bool = True):
    """Clean an RMVPE F0 curve (Hz per frame, 0 = unvoiced); returns (new array, islands clamped, frames clamped)."""
    f0 = np.array(f0, dtype=np.float64)
    f0[~np.isfinite(f0) | (f0 < f0_floor)] = 0.0
    if f0_ceiling > 0:
        f0[f0 > f0_ceiling] = 0.0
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
    islands, frames = clamp_octave_islands(f0, max_frames, context_frames, single_sided)
    src = f0.copy()  # median from one snapshot, so fixes don't cascade
    inner = (src[:-2] > 0) & (src[1:-1] > 0) & (src[2:] > 0)
    f0[1:-1][inner] = np.median([src[:-2], src[1:-1], src[2:]], axis=0)[inner]
    return f0, islands, frames


def applio_pad_s() -> float:
    """Seconds of reflect padding Applio puts before the audio before RMVPE sees it (Pipeline.t_pad, usually 1 s),
    read from the pipeline instance that called RMVPE.get_f0; 1.0 if it cannot be found."""
    frame = sys._getframe(1)
    while frame is not None:
        pipeline = frame.f_locals.get("self")
        if hasattr(pipeline, "t_pad") and hasattr(pipeline, "sample_rate"):
            return pipeline.t_pad / pipeline.sample_rate
        frame = frame.f_back
    return 1.0


def apply_f0_fixes(f0, fixes, ceiling: float = 0.0, offset_s: float = 0.0):
    """Multiply voiced frames in [start_s, end_s) by factor, for each [start_s, end_s, factor]; returns fixes that
    changed a frame. Times are on the input file's timeline; offset_s is the padding before it in the F0 curve.
    Runs last, so neither the cleanup nor the octave clamp undoes a manual fix. A fixed frame above
    the ceiling (if set) becomes unvoiced, like any other frame above it."""
    f0 = np.array(f0, dtype=np.float64)
    applied = 0
    for start_s, end_s, factor in fixes:
        start = max(0, math.floor((start_s + offset_s) * FPS))
        part = f0[start:max(start, math.ceil((end_s + offset_s) * FPS))]
        voiced = part > 0
        applied += bool(voiced.any())
        part[voiced] *= factor
    if ceiling > 0:
        f0[f0 > ceiling] = 0.0
    return f0, applied


def patch_rmvpe(rmvpe_cls, thred: float, clean: bool, f0_floor: float, f0_ceiling: float = 0.0, fixes=(),
                max_frames: int = 80, context_frames: int = 60, single_sided: bool = True) -> None:
    original = rmvpe_cls.get_f0

    def get_f0(self, x, filter_radius=0.03):
        f0 = original(self, x, filter_radius=thred)
        islands = frames = applied = 0
        if clean:  # clean_f0 or f0_floor > 0
            f0, islands, frames = clean_f0_curve(f0, f0_floor, f0_ceiling, max_frames, context_frames, single_sided)
        elif f0_ceiling > 0:
            f0 = np.array(f0, dtype=np.float64)
            f0[f0 > f0_ceiling] = 0.0
        offset = applio_pad_s() if fixes else 0.0
        if fixes:
            f0, applied = apply_f0_fixes(f0, fixes, f0_ceiling, offset)
        print(f"[f0] cleanup {'on' if clean else 'off'}, clamped {islands} island(s) ({frames} frames), "
              f"manual fixes applied: {applied}/{len(fixes)}" + (f" (offset {offset:.2f} s)" if fixes else ""),
              flush=True)
        return f0

    rmvpe_cls.get_f0 = get_f0


def main() -> None:
    limit_cpu_threads()
    log_device()
    core = Path(sys.argv[1]).resolve()
    here = str(Path(__file__).resolve().parent)
    if here in sys.path:
        sys.path.remove(here)  # don't shadow Applio modules with music_synth's
    for folder in (os.getcwd(), str(core.parent)):  # as core.py puts itself on sys.path
        if folder not in sys.path:
            sys.path.append(folder)
    env = os.environ.get
    thred = float(env("MUSIC_SYNTH_RMVPE_THRED", 0.03))
    f0_floor = float(env("MUSIC_SYNTH_F0_FLOOR", 0.0))
    if any(key in os.environ for key in F0_ENV) and ((Path.cwd() / "rvc").is_dir() or (core.parent / "rvc").is_dir()):
        from rvc.lib.predictors.f0 import RMVPE  # Applio's own module, in Applio's environment
        patch_rmvpe(RMVPE, thred, env("MUSIC_SYNTH_CLEAN_F0") == "1" or f0_floor > 0, f0_floor,
                    float(env("MUSIC_SYNTH_F0_CEILING", 0.0)), json.loads(env("MUSIC_SYNTH_F0_OCTAVE_FIXES", "[]")),
                    int(env("MUSIC_SYNTH_OCTAVE_CLAMP_MAX_FRAMES", 80)),
                    int(env("MUSIC_SYNTH_OCTAVE_CLAMP_CONTEXT_FRAMES", 60)),
                    env("MUSIC_SYNTH_OCTAVE_CLAMP_SINGLE_SIDED", "1") == "1")
    sys.argv = [str(core), *sys.argv[2:]]
    runpy.run_path(str(core), run_name="__main__")


if __name__ == "__main__":
    main()
