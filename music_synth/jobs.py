"""Persistent job queue: one worker thread runs one engine job at a time so jobs never share the GPU."""

import asyncio
import json
import os
import queue
import re
import shutil
import sqlite3
import threading
import time
import traceback
import uuid
import warnings
from pathlib import Path
from typing import Callable

from mcp.server.session import ServerSession

from .yue2 import Canceled
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPDeprecationWarning

warnings.filterwarnings("ignore", category=MCPDeprecationWarning)  # we use notifications/message on purpose

LOG_TAIL_LINES = 20
MAX_LISTENERS = 16

Runner = Callable[[dict, Path, Path], list[str]]  # (params, job_dir, log_path) -> output paths


class JobQueue:
    def __init__(self, workspace: Path, runners: dict[str, Runner], config: dict | None = None,
                 yue=None, processes=None):
        self.workspace = workspace
        # Env OUTPUT_DIR; config.toml's top-level output_dir is the fallback.
        self.output_dir = str(os.environ.get("OUTPUT_DIR")
                              or (config or {}).get("output_dir") or "").strip()
        self.runners = runners
        self.yue = yue
        self.processes = processes
        self.running_id: str | None = None
        self.lock = threading.Lock()
        self.listeners: list[tuple[ServerSession, asyncio.AbstractEventLoop]] = []  # clients to tell when a job ends
        self.db = sqlite3.connect(workspace / "jobs.sqlite3", check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, kind TEXT, params TEXT, state TEXT,"
            " outputs TEXT DEFAULT '[]', error TEXT, created REAL, updated REAL)"
        )
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(jobs)")}
        for column, ddl in (("warning", "TEXT"), ("copied", "TEXT DEFAULT '[]'")):  # added after the first release
            if column not in columns:
                self.db.execute(f"ALTER TABLE jobs ADD COLUMN {column} {ddl}")
        # A job that was running when the server stopped cannot be resumed mid-way.
        self._execute("UPDATE jobs SET state='error', error='interrupted', updated=? WHERE state='running'", time.time())
        self.pending: queue.Queue[str] = queue.Queue()
        for (job_id,) in self.db.execute("SELECT id FROM jobs WHERE state='queued' ORDER BY created").fetchall():
            self.pending.put(job_id)
        threading.Thread(target=self._work, daemon=True, name="music-synth-worker").start()

    def _execute(self, sql: str, *args) -> None:
        with self.lock:
            self.db.execute(sql, args)
            self.db.commit()

    def submit(self, kind: str, params: dict) -> str:
        job_id = uuid.uuid4().hex[:12]
        now = time.time()
        self._execute(
            "INSERT INTO jobs (id, kind, params, state, created, updated) VALUES (?, ?, ?, 'queued', ?, ?)",
            job_id, kind, json.dumps(params), now, now,
        )
        self.pending.put(job_id)
        return job_id

    def listen(self, session: ServerSession) -> None:
        """Remember a client's session (from a tool call) so job_done notices reach it, also for jobs it did not start."""
        loop = asyncio.get_running_loop()
        with self.lock:
            self.listeners = [(s, l) for s, l in self.listeners if s is not session][-(MAX_LISTENERS - 1):]
            self.listeners.append((session, loop))

    def _announce(self, job_id: str) -> None:
        """Send a notifications/message (logger "music-synth") with the job's final state to every known client.
        Best effort: a client that went away is skipped."""
        status = self.status(job_id)
        summary = {key: status[key] for key in ("job_id", "kind", "state", "outputs", "error", "warning", "copied_to")}
        level = "info" if status["state"] == "done" else "error"
        with self.lock:
            listeners = list(self.listeners)
        for session, loop in listeners:
            try:
                asyncio.run_coroutine_threadsafe(session.send_log_message(level, summary, logger="music-synth"), loop)
            except RuntimeError:  # that client's event loop is closed
                pass

    def status(self, job_id: str) -> dict:
        with self.lock:
            row = self.db.execute(
                "SELECT kind, state, outputs, error, warning, copied FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
        if row is None:
            raise ToolError(f"unknown job_id: {job_id}")
        kind, state, outputs, error, warning, copied = row
        log_path = self.workspace / "jobs" / job_id / "log.txt"
        log_tail = []  # a list of lines, so no client has to cope with newlines inside a JSON string
        if log_path.exists():
            log_tail = log_path.read_text("utf-8", errors="replace").splitlines()[-LOG_TAIL_LINES:]
        status = {"job_id": job_id, "kind": kind, "state": state, "outputs": json.loads(outputs),
                  "error": error, "warning": warning, "copied_to": json.loads(copied or "[]"),
                  "log_tail": log_tail}
        replay = self.workspace / "jobs" / job_id / "out" / "song.json"  # YuE2's replay request, saved next to the song
        if replay.is_file():
            request = json.loads(replay.read_text("utf-8"))
            status.update({key: request[key] for key in ("seed", "lm_seed") if key in request})
        score = self.workspace / "jobs" / job_id / "out" / "score.abc"
        if score.is_file():
            status["score"] = score.relative_to(self.workspace).as_posix()
        return status

    def _work(self) -> None:
        while True:
            job_id = self.pending.get()
            with self.lock:
                kind, params = self.db.execute("SELECT kind, params FROM jobs WHERE id=?", (job_id,)).fetchone()
            self.running_id = job_id  # before the state turns running, so cancel_job always finds it
            if self.yue:
                self.yue.stopping.clear()
            if self.processes:
                self.processes.stopping.clear()
            with self.lock:  # cancel_job may have taken it off the queue after it was put here
                started = self.db.execute("UPDATE jobs SET state='running', updated=? WHERE id=? AND state='queued'",
                                          (time.time(), job_id)).rowcount
                self.db.commit()
            if not started:
                self.running_id = None
                continue
            job_dir = self.workspace / "jobs" / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            log_path = job_dir / "log.txt"
            try:
                params = json.loads(params)
                outputs = self.runners[kind](params, job_dir, log_path)
                copied, warning = self._export(job_id, params.get("title"), outputs, log_path)
                self._execute("UPDATE jobs SET state='done', outputs=?, warning=?, copied=?, updated=? WHERE id=? AND state='running'",
                              json.dumps(outputs), warning, json.dumps(copied), time.time(), job_id)
            except Canceled:
                self._execute("UPDATE jobs SET state='canceled', updated=? WHERE id=? AND state='running'",
                              time.time(), job_id)
            except Exception as err:  # any engine failure ends this job only, never the worker
                with open(log_path, "a", encoding="utf-8") as log:
                    log.write(traceback.format_exc())
                self._execute("UPDATE jobs SET state='error', error=?, updated=? WHERE id=? AND state='running'",
                              str(err) or type(err).__name__, time.time(), job_id)
            self.running_id = None
            self._announce(job_id)

    def cancel(self, job_id: str) -> dict:
        """Stop a queued or running job and mark it canceled. Finished or unknown jobs are left alone."""
        with self.lock:
            row = self.db.execute("SELECT state, kind FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return {"job_id": job_id, "state": None, "message": f"unknown job_id: {job_id}"}
            state, kind = row
            queued = state == "queued" and self.db.execute(
                "UPDATE jobs SET state='canceled', updated=? WHERE id=? AND state='queued'",
                (time.time(), job_id)).rowcount == 1
            self.db.commit()
            if state == "queued" and not queued:  # the worker started it just now
                state = "running"
        if queued:
            self._announce(job_id)
            return {"job_id": job_id, "state": "canceled", "message": f"job {job_id} canceled"}
        if state != "running" or self.running_id != job_id:
            return {"job_id": job_id, "state": state, "message": f"job {job_id} already {state}"}
        if kind in ("generate_song", "audio_to_abc") and self.yue:
            self.yue.cancel_current()
        elif self.processes:
            self.processes.cancel()
        deadline = time.time() + 30
        while self.running_id == job_id and time.time() < deadline:
            time.sleep(0.05)
        final = self.status(job_id)["state"]
        return {"job_id": job_id, "state": final, "message": f"job {job_id} {final}"}

    def _export(self, job_id: str, title: str | None, outputs: list[str], log_path: Path) -> tuple[list[str], str | None]:
        """Copy a finished job's outputs (and a song's song.json and score.abc) to the output folder as
        <job id>-<title or file name>.<ext>. Returns (files copied, warning) instead of raising: the local outputs
        stay. Every copy, skip and failure is written to the job log."""
        copied: list[str] = []

        def log(line: str) -> None:
            with open(log_path, "a", encoding="utf-8") as out:
                out.write(line + "\n")

        if not self.output_dir:
            log("no output folder configured (OUTPUT_DIR): outputs stay in the workspace")
            return copied, None
        try:
            target = Path(self.output_dir)
            if not target.is_absolute():  # a Windows share written with one leading backslash would land on the current drive
                raise OSError("not an absolute path (a Windows share is \\\\server\\share, with two leading backslashes)")
            target.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^\w-]+", "-", title or "").strip("-_")[:60]
            for relative in outputs:
                source = self.workspace / relative
                stem = source.stem if not slug or len(outputs) > 1 else ""  # keep several outputs apart
                name = "-".join(part for part in (job_id, slug, stem) if part)
                files = [(source, target / f"{name}{source.suffix}")]
                for extra in (source.with_suffix(".json"), source.parent / "score.abc"):  # a song's replay request and score
                    if extra != source and extra.is_file():
                        files.append((extra, target / f"{name}{extra.suffix}"))
                for src, dest in files:
                    shutil.copy2(src, dest)
                    if not dest.is_file() or dest.stat().st_size != src.stat().st_size:
                        raise OSError(f"{dest} is missing or incomplete after the copy")
                    copied.append(str(dest))
                    log(f"copied {src.name} -> {dest}")
        except Exception as err:  # a copy problem never fails the job; it shows up as a warning
            warning = f"could not copy outputs to output folder {self.output_dir}: {err}"
            log(warning)
            return copied, warning
        return copied, None
