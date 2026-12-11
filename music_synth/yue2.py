"""YuE2 (yue2.cpp) song engine: an HTTP server we talk to, and optionally start and stop ourselves."""

import atexit
import contextlib
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8087"
DEFAULT_ARGS = ("--model models/YuE2-3B-Q8_0.gguf --vae models/YuE2-Vae-F32.gguf"
                " --transcriber models/SheetSage2-Q8_0.gguf"
                " --tokenizer models/yue2-mothersuperior-realaudio-tokenizer-v4-Q8_0.gguf --adapters adapters")
STARTUP_TIMEOUT_S = 300
JOB_TIMEOUT_MIN_S = 3600  # a job may always run this long,
JOB_TIMEOUT_PER_AUDIO_S = 60  # and this long per second of requested audio (150 s of audio: 2.5 hours)
POLL_S = 2


class Canceled(Exception):
    """The job was stopped by cancel_job."""


def setting(config: dict, name: str, default):
    """Env YUE2_<NAME>; config.toml's [yue2] table is the fallback."""
    value = os.environ.get(f"YUE2_{name.upper()}")
    if value is None:
        return config.get("yue2", {}).get(name, default)
    return value.strip().lower() in ("1", "true", "yes", "on") if isinstance(default, bool) else value


def parse_result(content_type: str, body: bytes) -> list[tuple[str, bytes]]:
    """The parts of YuE2's multipart/mixed result as (content type, data), in order: per track, its JSON replay
    request, its audio and its latents."""
    boundary = re.search(r'boundary="?([^";]+)', content_type)
    if not boundary:
        raise RuntimeError(f"YuE2 result is not multipart: {content_type}")
    parts = []
    for chunk in body.split(b"--" + boundary.group(1).encode())[1:]:
        head, sep, data = chunk.partition(b"\r\n\r\n")
        kind = re.search(rb"(?i)content-type:\s*([^;\r\n]+)", head) if sep else None
        if kind:
            parts.append((kind.group(1).decode().strip().lower(), data[:-2] if data.endswith(b"\r\n") else data))
    return parts


class Yue2:
    def __init__(self, config: dict, log_path: Path):
        self.url = str(setting(config, "url", DEFAULT_URL)).rstrip("/")
        self.dir = str(setting(config, "dir", "")).strip()
        self.autostart = bool(self.dir) and setting(config, "autostart", False)
        self.args = shlex.split(str(setting(config, "args", DEFAULT_ARGS)).replace("\\", "/"))
        timeout = str(setting(config, "job_timeout", "")).strip()
        try:
            self.job_timeout = float(timeout) if timeout else None  # seconds; None scales with the duration
        except ValueError:
            raise ValueError(f"YUE2_JOB_TIMEOUT must be a number of seconds, not {timeout!r}") from None
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.current_id: str | None = None  # YuE2's id of the song being generated
        self.stopping = threading.Event()  # set by cancel_job while a song runs
        atexit.register(self.stop)

    def _request(self, path: str, body: dict | None = None, timeout: float = 30):
        request = urllib.request.Request(
            self.url + path, data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"} if body is not None else {})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.headers.get("Content-Type", ""), response.read()
        except urllib.error.HTTPError as err:
            try:
                detail = json.loads(err.read())["error"]
            except (ValueError, KeyError, TypeError):
                detail = err.reason
            raise RuntimeError(f"YuE2 {path.split('?')[0]} failed: {detail}") from None

    def healthy(self) -> bool:
        try:
            return json.loads(self._request("/health", timeout=3)[1]).get("status") == "ok"
        except (OSError, ValueError, RuntimeError):
            return False

    def start(self) -> None:
        """Launch yue-server from the YuE2 folder, unless something already answers at the address."""
        if not self.autostart or (self.proc and self.proc.poll() is None) or self.healthy():
            return
        root = Path(self.dir)
        exe = root / "build" / "Release" / "yue-server.exe" if os.name == "nt" else root / "build" / "yue-server"
        if not exe.is_file():
            raise RuntimeError(f"YuE2 server not found: {exe} (check the YuE2 folder setting)")
        port = urllib.parse.urlparse(self.url).port or 8087
        env = {**os.environ, "PATH": f"{exe.parent}{os.pathsep}{os.environ.get('PATH', '')}"}  # for the DLLs next to it
        with open(self.log_path, "ab") as log:
            self.proc = subprocess.Popen(
                [str(exe), "--host", "127.0.0.1", "--port", str(port), *self.args], cwd=root, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if os.name == "nt":
            _kill_with_us(self.proc)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def wait_ready(self) -> None:
        self.start()
        deadline = time.time() + STARTUP_TIMEOUT_S
        while not self.healthy():
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"YuE2 exited with code {self.proc.returncode}; see {self.log_path.name}")
            if not self.proc or time.time() > deadline:
                raise RuntimeError(f"YuE2 is not answering at {self.url}: start it, or set the YuE2 folder"
                                   " and set YUE2_AUTOSTART=true")
            time.sleep(1)

    def timeout_for(self, request: dict) -> float:
        """Seconds one song may run: YUE2_JOB_TIMEOUT if set, else it scales with the requested duration."""
        return self.job_timeout or max(JOB_TIMEOUT_MIN_S, JOB_TIMEOUT_PER_AUDIO_S * float(request.get("duration") or 0))

    def generate(self, request: dict, log) -> tuple[bytes, str, bytes | None]:
        """Run one song through the server and return the first track's audio, its file extension and the JSON
        replay request that sits just before it (with the seeds it used), if YuE2 sent one."""
        self.wait_ready()
        job_id = json.loads(self._request("/synth", {"output_format": "mp3", **request})[1])["id"]
        self.current_id = job_id
        log(f"YuE2 job {job_id}")
        query = f"/job?id={urllib.parse.quote(job_id)}"
        timeout = self.timeout_for(request)
        deadline = time.time() + timeout
        try:
            while True:
                if self.stopping.is_set():
                    raise Canceled("canceled")
                status = json.loads(self._request(query)[1])["status"]
                if status == "done":
                    break
                if status == "cancelled" and self.stopping.is_set():
                    raise Canceled("canceled")
                if status != "running":
                    raise RuntimeError(f"YuE2 job {status}; see {self.log_path.name}")
                if time.time() > deadline:
                    raise RuntimeError(f"YuE2 job timed out after {timeout:.0f} s (set YUE2_JOB_TIMEOUT to change it)")
                time.sleep(POLL_S)
        except BaseException as err:
            if self.stopping.is_set() and not isinstance(err, Canceled):
                self.stop_synth(job_id, log)  # cancel_job stopped the server under us
                raise Canceled("canceled") from None
            self.stop_synth(job_id, log)  # don't leave the GPU busy with an abandoned job
            raise
        finally:
            self.current_id = None
        content_type, body = self._request(f"{query}&result=1", timeout=300)
        parts = parse_result(content_type, body)
        for i, (kind, data) in enumerate(parts):
            if kind.startswith("audio/"):  # the first track's audio; its replay request is the JSON part before it
                replay = parts[i - 1][1] if i and parts[i - 1][0] == "application/json" else None
                return data, ".wav" if kind == "audio/wav" else ".mp3", replay
        raise RuntimeError("YuE2 returned no audio")

    def stop_synth(self, job_id: str, log=None) -> None:
        """Cancel one YuE2 job with POST /job?id=N&cancel=1. If that fails, kill yue-server and, with autostart,
        start it again."""
        try:
            self._request(f"/job?id={urllib.parse.quote(job_id)}&cancel=1", {})
            return
        except Exception as err:
            if log:
                log(f"YuE2 cancel failed ({err}); stopping yue-server")
        self.kill_server()

    def kill_server(self) -> None:
        """Stop yue-server: the child we started, else the process by name. With autostart, start it again."""
        if self.proc and self.proc.poll() is None:
            self.stop()
        elif os.name == "nt":
            subprocess.run(["taskkill", "/IM", "yue-server.exe", "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            subprocess.run(["pkill", "-x", "yue-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if self.autostart:
            with contextlib.suppress(RuntimeError):
                self.start()

    def cancel_current(self) -> None:
        """cancel_job on the running song: the poll loop stops, and YuE2 is told to cancel now."""
        self.stopping.set()
        if self.current_id:
            self.stop_synth(self.current_id)


def _kill_with_us(proc: subprocess.Popen) -> None:
    """Windows: put the child in a job object that dies with us, even when the host stops this process."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                    ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD), ("f", ctypes.c_size_t),
                    ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("p", ctypes.c_size_t), ("q", ctypes.c_size_t),
                    ("r", ctypes.c_size_t), ("s", ctypes.c_size_t)]

    global _job
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        job = k32.CreateJobObjectW(None, None)
        info = Extended()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not (k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
                and k32.AssignProcessToJobObject(job, int(proc._handle))):
            raise OSError(ctypes.get_last_error())
        _job = job  # keep the handle open until this process ends
    except Exception as err:  # still stopped by atexit on a normal exit
        print(f"music-synth: could not tie YuE2 to this process: {err}", file=sys.stderr)


_job = None
