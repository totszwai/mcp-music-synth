import base64
import json
import ctypes
import os
import shlex
import shutil
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from mcp import Client
from starlette.testclient import TestClient

from fake_yue2 import MP3, SCORE, WAV as SONG_WAV, FakeYue2
from music_synth.__main__ import default_config
from music_synth.server import build_server, load_config
from music_synth.yue2 import Yue2

FAKE = Path(__file__).with_name("fake_engine.py")
ALL_ENGINES = ("applio", "demucs", "separator", "ffmpeg")


@pytest.fixture(autouse=True)
def no_settings_env(monkeypatch):
    monkeypatch.setattr("music_synth.yue2.POLL_S", 0.05)
    for name in [n for n in os.environ if n.startswith("YUE2_")
                 or n.startswith(("DEMUCS_", "SEPARATOR_", "APPLIO_")) or n in ("OUTPUT_DIR", "MUSIC_SYNTH_WORKSPACE")]:
        monkeypatch.delenv(name)


def make_config(tmp_path: Path, engines=ALL_ENGINES, yue2_url: str | None = None) -> dict:
    lines = ['workspace = "ws"']
    for engine in engines:
        command = json.dumps([sys.executable, str(FAKE), engine])
        lines.append(f"[engines.{engine}]\ncommand = {command}")
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "config.toml"
    path.write_text("\n".join(lines), "utf-8")
    config = load_config(path)
    if yue2_url:
        config["yue2"] = {"url": yue2_url}
    return config


def call(mcp, tool: str, **args) -> dict:
    async def run():
        async with Client(mcp) as client:
            result = await client.call_tool(tool, args)
            text = result.content[0].text
            return {"error": text} if result.is_error else json.loads(text)
    return anyio.run(run)


def wait_done(mcp, job_id: str) -> dict:
    for _ in range(200):
        status = call(mcp, "job_status", job_id=job_id)
        if status["state"] in ("done", "error"):
            return status
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never finished")


def run_job(mcp, tool: str, **args) -> list[str]:
    status = wait_done(mcp, call(mcp, tool, **args)["job_id"])
    assert status["state"] == "done", status
    return status["outputs"]


def fake_demucs(monkeypatch, mode: str = "demucs") -> None:
    monkeypatch.setenv("DEMUCS_CMD", f'"{sys.executable}" "{FAKE}" {mode}')


WAV = base64.b64encode(b"RIFF fake clip").decode()


def test_full_song_pipeline(tmp_path):
    yue2 = FakeYue2()
    config = make_config(tmp_path, yue2_url=yue2.url)
    mcp = build_server(config)
    workspace = config["workspace"]

    [song] = run_job(mcp, "generate_song", lyrics="[verse]\nla la", style="pop, female vocal", duration=30)
    assert yue2.requests == [{"lyrics": "[verse]\nla la", "style": "pop, female vocal", "duration": 30,
                              "output_format": "mp3"}]
    assert song.endswith("/song.mp3") and (workspace / song).read_bytes() == MP3  # first track, bytes intact

    vocals, instrumental = run_job(mcp, "separate_stems", input=song)
    assert vocals.endswith("/vocals.wav") and instrumental.endswith("/no_vocals.wav")

    clip = call(mcp, "put_file", name="singer-clips/01.wav", content_base64=WAV)["path"]
    assert clip == "inputs/singer-clips/01.wav"
    assert run_job(mcp, "train_voice", name="singer", clips_dir="inputs/singer-clips", epochs=10) == [
        "models/singer/singer.pth", "models/singer/singer.index"]

    [converted] = run_job(mcp, "convert_voice", input=vocals, model="singer", pitch_shift=2)
    [mixed] = run_job(mcp, "mix", vocals=converted, instrumental=instrumental, vocal_gain_db=-3)

    fetched = call(mcp, "get_file", path=mixed)
    assert base64.b64decode(fetched["content_base64"])[:4] == b"RIFF"


def test_song_seed_options_and_replay(tmp_path):
    yue2 = FakeYue2()
    config = make_config(tmp_path, yue2_url=yue2.url)
    mcp = build_server(config)
    workspace = config["workspace"]

    job = call(mcp, "generate_song", style="pop", lyrics="", duration=30, seed=5,
               options={"seed": 1, "lm_seed": 7, "steps": 16, "output_format": "wav16"})["job_id"]
    status = wait_done(mcp, job)
    assert yue2.requests == [{"style": "pop", "lyrics": "", "duration": 30, "seed": 5, "lm_seed": 7, "steps": 16,
                              "output_format": "wav16"}]  # the explicit seed wins over options
    [song] = status["outputs"]
    assert song.endswith("/song.wav") and (workspace / song).read_bytes() == SONG_WAV
    assert (status["seed"], status["lm_seed"]) == (11, 22)  # from YuE2's replay request, saved next to the song
    assert json.loads((workspace / song).with_suffix(".json").read_text()) == {"seed": 11, "lm_seed": 22}

    bad = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=30,
                              options={"output_format": "flac"})["job_id"])
    assert bad["state"] == "error" and bad["error"] == "YuE2 /synth failed: unknown output format"


def test_engine_failure_marks_job_error(tmp_path):
    config = make_config(tmp_path)
    config["engines"]["demucs"]["command"] = [sys.executable, str(FAKE), "silent"]  # exits 0, writes nothing
    config["engines"]["ffmpeg"]["command"] = [sys.executable, "-c", "import sys; sys.exit(3)"]
    mcp = build_server(config)
    clip = call(mcp, "put_file", name="song.wav", content_base64=WAV)["path"]

    stems = wait_done(mcp, call(mcp, "separate_stems", input=clip, splitter="demucs")["job_id"])
    assert stems["state"] == "error" and "Demucs produced no output" in stems["error"]
    mixed = wait_done(mcp, call(mcp, "mix", vocals=clip, instrumental=clip)["job_id"])
    assert mixed["state"] == "error" and "exited with code 3" in mixed["error"]
    assert "not found" in call(mcp, "convert_voice", input=clip, model="nobody")["error"]


def test_restart_marks_running_job_interrupted(tmp_path):
    config = make_config(tmp_path, yue2_url=FakeYue2().url)
    first = build_server(config)
    [song] = run_job(first, "generate_song", lyrics="[Instrumental]", style="lofi", duration=10)
    first.jobs._execute("INSERT INTO jobs (id, kind, params, state, created, updated)"
                        " VALUES ('stuck', 'mix', '{}', 'running', 0, 0)")

    second = build_server(config)
    assert call(second, "job_status", job_id="stuck")["error"] == "interrupted"
    done = [r for r in second.jobs.db.execute("SELECT id, outputs FROM jobs WHERE state='done'")]
    assert json.loads(done[0][1]) == [song]


def test_paths_outside_workspace_are_rejected(tmp_path):
    config = make_config(tmp_path)
    mcp = build_server(config, public_url="http://box:8765")
    (tmp_path / "secret.txt").write_text("nope")
    for path in ("../secret.txt", str(tmp_path / "secret.txt"), "..\\secret.txt"):
        assert "error" in call(mcp, "get_file", path=path)
    for name in ("../evil.wav", "a/../../evil.wav", "CON.wav", ".hidden"):
        assert "unsafe name" in call(mcp, "put_file", name=name, content_base64=WAV)["error"]
    assert not (tmp_path / "evil.wav").exists()

    clip = call(mcp, "put_file", name="clip.wav", content_base64=WAV)["path"]
    assert call(mcp, "get_file", path=clip)["url"] == "http://box:8765/files/inputs/clip.wav"
    http = TestClient(mcp.streamable_http_app())
    assert http.get("/files/inputs/clip.wav").content == base64.b64decode(WAV)
    assert http.get("/files/%2E%2E/secret.txt").status_code == 404


def test_missing_engine_is_a_clear_tool_error(tmp_path, monkeypatch):
    fake_demucs(monkeypatch)
    mcp = build_server(make_config(tmp_path, engines=()))
    clip = call(mcp, "put_file", name="song.wav", content_base64=WAV)["path"]
    assert run_job(mcp, "separate_stems", input=clip, splitter="demucs")  # Demucs needs no config: it runs through uvx

    config = make_config(tmp_path)
    config["engines"]["ffmpeg"]["command"] = ["definitely-not-installed-ffmpeg"]
    error = call(build_server(config), "mix", vocals=clip, instrumental=clip)["error"]
    assert "engine 'ffmpeg' not found" in error


def test_song_failures_are_job_errors(tmp_path):
    down = build_server(make_config(tmp_path, yue2_url="http://127.0.0.1:9"))  # nothing listens here
    status = wait_done(down, call(down, "generate_song", style="pop", lyrics="", duration=10)["job_id"])
    assert status["state"] == "error" and "not answering" in status["error"]

    failing = build_server(make_config(tmp_path / "f", yue2_url=FakeYue2(fail=True).url))
    status = wait_done(failing, call(failing, "generate_song", style="pop", lyrics="", duration=10)["job_id"])
    assert status["state"] == "error" and "failed" in status["error"]

    mcp = build_server(make_config(tmp_path / "v"))
    assert "style and/or lyrics" in call(mcp, "generate_song", style=" ", lyrics="", duration=10)["error"]
    assert "duration must be" in call(mcp, "generate_song", style="pop", lyrics="", duration=5)["error"]


def test_too_long_song_reports_the_maximum_duration(tmp_path):
    yue2 = FakeYue2(fail=True)
    yue2.log_path = tmp_path / "ws" / "yue2.log"
    yue2.log_path.parent.mkdir()
    stale = "[AR] FATAL: prefix 100 + budget 9000 + end exceeds context 8192\n"
    yue2.log_path.write_text(stale)  # an earlier job's failure must not be blamed on this one
    mcp = build_server(make_config(tmp_path, yue2_url=yue2.url))

    yue2.fail_log = ("[AR] Frame budget clamped to 6000 by the requested duration (240.0 s)\n"
                     "[AR] FATAL: prefix 2538 + budget 6000 + end exceeds context 8192\n")
    status = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=240)["job_id"])
    assert status["state"] == "error"
    assert status["error"] == ("Song too long for YuE2: the prompt uses 2538 of 8192 tokens, so the maximum duration"
                               " is about 226 s; shorten the duration, lyrics or score, or use cot=melody")

    yue2.fail_log = "[AR] FATAL: out of memory\n"
    status = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=240)["job_id"])
    assert status["error"] == "YuE2 job failed; see yue2.log"


def test_settings_come_from_env(tmp_path, monkeypatch):
    yue2 = FakeYue2()
    monkeypatch.setenv("YUE2_URL", yue2.url)
    mcp = build_server(make_config(tmp_path, yue2_url="http://127.0.0.1:9"))  # the env wins over config.toml
    assert run_job(mcp, "generate_song", style="pop", lyrics="", duration=10)
    assert len(yue2.requests) == 1


def fake_yue2_dir(tmp_path: Path) -> Path:
    exe = tmp_path / "yue2" / "build" / "yue-server"
    exe.parent.mkdir(parents=True)
    runner = Path(__file__).with_name("fake_yue2.py")
    exe.write_text(f"#!{sys.executable}\nimport runpy\nrunpy.run_path({str(runner)!r}, run_name='__main__')\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe.parent.parent


@pytest.mark.skipif(sys.platform == "win32", reason="the fake server binary is a shebang script")
def test_autostart_runs_and_stops_yue2(tmp_path, monkeypatch):
    probe = FakeYue2()
    port = probe.server_address[1]  # borrow a free port, then free it
    probe.shutdown()
    probe.server_close()
    monkeypatch.setenv("YUE2_DIR", str(fake_yue2_dir(tmp_path)))
    monkeypatch.setenv("YUE2_AUTOSTART", "true")
    monkeypatch.setenv("YUE2_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("YUE2_ARGS", "--model models\\a.gguf --adapters adapters")
    mcp = build_server(make_config(tmp_path))
    proc = mcp.yue.proc
    assert proc and run_job(mcp, "generate_song", style="pop", lyrics="", duration=10)
    log = (tmp_path / "ws" / "yue2.log").read_text()
    assert "host='127.0.0.1'" in log and "model='models/a.gguf'" in log and "adapters='adapters'" in log
    mcp.yue.stop()
    assert proc.poll() is not None


@pytest.mark.skipif(sys.platform == "win32", reason="the fake server binary is a shebang script")
def test_autostart_skips_a_server_that_already_answers(tmp_path, monkeypatch):
    running = FakeYue2()
    monkeypatch.setenv("YUE2_DIR", str(fake_yue2_dir(tmp_path)))
    monkeypatch.setenv("YUE2_AUTOSTART", "true")
    mcp = build_server(make_config(tmp_path, yue2_url=running.url))
    assert mcp.yue.proc is None
    assert run_job(mcp, "generate_song", style="pop", lyrics="", duration=10)


def test_batch_of_songs_runs_in_order_past_a_failure(tmp_path):
    yue2 = FakeYue2()
    mcp = build_server(make_config(tmp_path, yue2_url=yue2.url))
    songs = [{"style": style, "lyrics": "", "duration": 10} for style in ("one", "fail", "three")]
    ids = call(mcp, "generate_songs", songs=songs)["job_ids"]
    assert len(ids) == 3 and len(set(ids)) == 3
    states = [wait_done(mcp, job)["state"] for job in ids]
    assert states == ["done", "error", "done"]
    assert [r["style"] for r in yue2.requests] == ["one", "fail", "three"]

    bad = call(mcp, "generate_songs", songs=[songs[0], {"style": "x", "lyrics": "", "duration": 5}])
    assert "songs[1]: duration must be" in bad["error"]
    assert len(yue2.requests) == 3  # an invalid batch queues nothing


def test_output_folder_gets_readable_copies(tmp_path, monkeypatch):
    out = tmp_path / "share" / "agent"
    monkeypatch.setenv("OUTPUT_DIR", str(out))
    config = make_config(tmp_path, yue2_url=FakeYue2().url)
    mcp = build_server(config)
    workspace = config["workspace"]

    job = call(mcp, "generate_song", style="pop", lyrics="", duration=10, title="singer: Night/Drive?")["job_id"]
    status = wait_done(mcp, job)
    assert status["state"] == "done" and status["warning"] is None
    assert sorted(p.name for p in out.iterdir()) == [f"{job}-singer-Night-Drive.json", f"{job}-singer-Night-Drive.mp3"]
    assert (out / f"{job}-singer-Night-Drive.mp3").read_bytes() == MP3
    assert json.loads((out / f"{job}-singer-Night-Drive.json").read_text()) == {"seed": 11, "lm_seed": 22}
    assert (workspace / status["outputs"][0]).read_bytes() == MP3  # local copy stays, get_file keeps working

    plain = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=10)["job_id"])
    assert (out / f"{plain['job_id']}-song.mp3").is_file()  # no title: the file name


def test_output_folder_failure_is_a_warning(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")
    monkeypatch.setenv("OUTPUT_DIR", str(blocker / "songs"))
    config = make_config(tmp_path, yue2_url=FakeYue2().url)
    mcp = build_server(config)
    status = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=10)["job_id"])
    assert status["state"] == "done"
    assert status["warning"].startswith(f"could not copy outputs to output folder {blocker / 'songs'}")
    assert (config["workspace"] / status["outputs"][0]).read_bytes() == MP3


def test_relative_output_folder_is_a_warning_and_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_DIR", "share-agent")  # no drive / share: it would land in the working folder
    config = make_config(tmp_path, yue2_url=FakeYue2().url)
    mcp = build_server(config)
    status = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=10)["job_id"])
    assert status["state"] == "done" and "not an absolute path" in status["warning"]
    assert status["copied_to"] == [] and "not an absolute path" in "\n".join(status["log_tail"])


def test_copies_are_listed_and_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "share"))
    mcp = build_server(make_config(tmp_path, yue2_url=FakeYue2().url))
    status = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=10)["job_id"])
    assert status["copied_to"] == [str(tmp_path / "share" / f"{status['job_id']}-song.{ext}") for ext in ("mp3", "json")]
    assert f"copied song.mp3 -> {status['copied_to'][0]}" in status["log_tail"]
    assert isinstance(status["log_tail"], list)


def test_job_timeout_scales_with_duration_and_env_overrides(tmp_path, monkeypatch):
    yue = Yue2({}, tmp_path / "yue2.log")
    assert yue.timeout_for({"duration": 30}) == 3600  # floor
    assert yue.timeout_for({"duration": 150}) == 9000  # 60 s per second of audio
    monkeypatch.setenv("YUE2_JOB_TIMEOUT", "120")
    assert Yue2({}, tmp_path / "yue2.log").timeout_for({"duration": 150}) == 120
    monkeypatch.setenv("YUE2_JOB_TIMEOUT", "soon")
    with pytest.raises(ValueError, match="YUE2_JOB_TIMEOUT"):
        Yue2({}, tmp_path / "yue2.log")


def test_finished_job_sends_a_notification(tmp_path):
    mcp = build_server(make_config(tmp_path, yue2_url=FakeYue2().url))
    seen = []

    async def run():
        async def on_log(params):
            seen.append(params)
        async with Client(mcp, logging_callback=on_log, mode="legacy") as client:
            result = await client.call_tool("generate_song", {"style": "pop", "lyrics": "", "duration": 10})
            job_id = json.loads(result.content[0].text)["job_id"]
            with anyio.fail_after(10):
                while not seen:
                    await anyio.sleep(0.05)
            return job_id
    job_id = anyio.run(run)
    assert seen[0].logger == "music-synth" and seen[0].level == "info"
    assert seen[0].data["job_id"] == job_id and seen[0].data["state"] == "done"


def test_restart_resumes_queued_jobs(tmp_path):
    config = make_config(tmp_path, yue2_url=FakeYue2().url)
    first = build_server(config)
    first.jobs._execute("INSERT INTO jobs (id, kind, params, state, created, updated)"
                        " VALUES ('waiting', 'generate_song', ?, 'queued', 1, 1)",
                        json.dumps({"style": "pop", "lyrics": "", "duration": 10}))
    assert wait_done(build_server(config), "waiting")["state"] == "done"


def test_env_names_win_over_config_toml(tmp_path, monkeypatch):
    monkeypatch.setenv("YUE2_URL", "http://env:1")
    monkeypatch.setenv("YUE2_AUTOSTART", "false")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "env-out"))
    config = make_config(tmp_path)
    config["yue2"] = {"url": "http://file:1", "autostart": True}
    config["output_dir"] = str(tmp_path / "file-out")
    mcp = build_server(config)
    assert mcp.yue.url == "http://env:1" and mcp.yue.autostart is False
    assert mcp.jobs.output_dir == str(tmp_path / "env-out")


def test_workspace_env_and_default_config_outside_the_package(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIC_SYNTH_WORKSPACE", str(tmp_path / "data"))
    assert load_config(tmp_path / "missing.toml")["workspace"] == tmp_path / "data"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    default = default_config()
    assert default == tmp_path / "xdg" / "music-synth" / "config.toml"
    assert not default.is_relative_to(Path(__file__).resolve().parent.parent / "music_synth")


def test_separate_stems_by_job_id_and_copies_stems(tmp_path, monkeypatch):
    out = tmp_path / "share"
    monkeypatch.setenv("OUTPUT_DIR", str(out))
    config = make_config(tmp_path, engines=(), yue2_url=FakeYue2().url)
    mcp = build_server(config)
    song = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=10)["job_id"])
    fake_demucs(monkeypatch)

    stems = wait_done(mcp, call(mcp, "separate_stems", input=song["job_id"], splitter="demucs")["job_id"])
    assert stems["state"] == "done", stems
    assert [Path(o).name for o in stems["outputs"]] == ["vocals.wav", "no_vocals.wav"]
    assert all((config["workspace"] / o).is_file() for o in stems["outputs"])
    assert sorted(Path(c).name for c in stems["copied_to"]) == [
        f"{stems['job_id']}-no_vocals.wav", f"{stems['job_id']}-vocals.wav"]
    log = "\n".join(stems["log_tail"])
    assert "song.mp3" in log and "--two-stems=vocals" in log  # the song job's output was the input


def test_demucs_command_default_override_and_timeout(tmp_path, monkeypatch):
    from music_synth.engines import stem_command, stem_timeout

    def demucs_command(config):
        return stem_command(config, "demucs")

    def demucs_timeout(config):
        return stem_timeout(config, "demucs")

    assert demucs_command({}) == [
        "uvx", "--python", "3.11", "--from", "demucs", "--with", "numpy", "demucs"]
    assert stem_command({}, "separator") == [
        "uvx", "--python", "3.11", "--from", "audio-separator[cpu]==0.49.1", "audio-separator"]
    assert stem_timeout({}, "separator") == 7200
    configured = {"engines": {"demucs": {"command": ["C:/demucs/python.exe", "-m", "demucs"]}}}
    assert demucs_command(configured) == ["C:/demucs/python.exe", "-m", "demucs"]
    monkeypatch.setenv("DEMUCS_CMD", '"C:\\tools\\demucs\\python.exe" -m demucs')
    assert demucs_command(configured) == ["C:/tools/demucs/python.exe", "-m", "demucs"]  # env wins
    assert demucs_timeout({}) == 1800
    monkeypatch.setenv("DEMUCS_TIMEOUT", "60")
    assert demucs_timeout({}) == 60


def test_demucs_failure_and_timeout_are_job_errors(tmp_path, monkeypatch):
    config = make_config(tmp_path, engines=(), yue2_url=FakeYue2().url)
    mcp = build_server(config)
    clip = call(mcp, "put_file", name="song.wav", content_base64=WAV)["path"]

    monkeypatch.setenv("DEMUCS_CMD", shlex.join([sys.executable, "-c", "import sys; print('boom: no model', file=sys.stderr); sys.exit(2)"]))
    failed = wait_done(mcp, call(mcp, "separate_stems", input=clip, splitter="demucs")["job_id"])
    assert failed["state"] == "error" and "Demucs exited with code 2" in failed["error"]
    assert "boom: no model" in failed["error"]

    monkeypatch.setenv("DEMUCS_CMD", shlex.join([sys.executable, "-c", "import time; time.sleep(30)"]))
    monkeypatch.setenv("DEMUCS_TIMEOUT", "1")
    slow = wait_done(mcp, call(mcp, "separate_stems", input=clip, splitter="demucs")["job_id"])
    assert slow["state"] == "error" and "Demucs timed out after 1 s" in slow["error"]

    assert run_job(mcp, "generate_song", style="pop", lyrics="", duration=10)  # songs are unaffected


def wait_state(mcp, job_id, *states):
    for _ in range(200):
        status = call(mcp, "job_status", job_id=job_id)
        if status["state"] in states:
            return status
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never reached {states}")


def test_cancel_queued_running_song_and_finished(tmp_path):
    yue2 = FakeYue2()
    yue2.hold = True
    mcp = build_server(make_config(tmp_path, yue2_url=yue2.url))
    running = call(mcp, "generate_song", style="pop", lyrics="", duration=10)["job_id"]
    wait_state(mcp, running, "running")
    queued = call(mcp, "generate_song", style="pop", lyrics="", duration=10)["job_id"]

    assert call(mcp, "cancel_job", job_id=queued)["state"] == "canceled"
    assert call(mcp, "job_status", job_id=queued)["state"] == "canceled"
    rows = dict(mcp.jobs.db.execute("SELECT id, state FROM jobs").fetchall())
    assert rows[queued] == "canceled"

    result = call(mcp, "cancel_job", job_id=running)
    assert result["state"] == "canceled", result
    assert set(yue2.cancels) == {"job1"}  # POST /job?id=<YuE2 id>&cancel=1
    assert wait_state(mcp, running, "canceled")["state"] == "canceled"

    again = call(mcp, "cancel_job", job_id=running)
    assert again["state"] == "canceled" and "already canceled" in again["message"]
    unknown = call(mcp, "cancel_job", job_id="nope")
    assert unknown["state"] is None and "unknown job_id" in unknown["message"]


def test_cancel_running_subprocess_kills_the_tree(tmp_path, monkeypatch):
    marker = tmp_path / "child-alive"
    script = tmp_path / "engine.py"  # starts a grandchild, like uvx starting Demucs
    grandchild = f"import time, pathlib; time.sleep(2); pathlib.Path({str(marker)!r}).write_text('x')"
    script.write_text(f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {grandchild!r}])\ntime.sleep(30)\n")
    monkeypatch.setenv("DEMUCS_CMD", shlex.join([sys.executable, str(script)]))
    mcp = build_server(make_config(tmp_path, engines=(), yue2_url=FakeYue2().url))
    clip = call(mcp, "put_file", name="song.wav", content_base64=WAV)["path"]
    job = call(mcp, "separate_stems", input=clip, splitter="demucs")["job_id"]
    wait_state(mcp, job, "running")
    time.sleep(0.5)
    assert call(mcp, "cancel_job", job_id=job)["state"] == "canceled"
    time.sleep(2.5)
    assert not marker.exists()  # the grandchild was killed too


def test_timeout_cancels_the_yue2_job(tmp_path, monkeypatch):
    yue2 = FakeYue2()
    yue2.hold = True
    monkeypatch.setenv("YUE2_JOB_TIMEOUT", "1")
    mcp = build_server(make_config(tmp_path, yue2_url=yue2.url))
    status = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=10)["job_id"])
    assert status["state"] == "error" and "timed out" in status["error"]
    assert yue2.cancels == ["job1"]


def test_failed_yue2_cancel_stops_the_server(tmp_path, monkeypatch):
    yue2 = FakeYue2()
    yue2.hold = True
    yue2.refuse_cancel = True
    mcp = build_server(make_config(tmp_path, yue2_url=yue2.url))
    killed = []
    monkeypatch.setattr(mcp.yue, "kill_server", lambda: killed.append(True))
    job = call(mcp, "generate_song", style="pop", lyrics="", duration=10)["job_id"]
    wait_state(mcp, job, "running")
    for _ in range(100):
        if mcp.yue.current_id:
            break
        time.sleep(0.05)
    assert call(mcp, "cancel_job", job_id=job)["state"] == "canceled"
    assert killed


def test_separate_stems_model_and_shifts(tmp_path, monkeypatch):
    config = make_config(tmp_path, engines=())
    mcp = build_server(config)
    clip = call(mcp, "put_file", name="song.wav", content_base64=WAV)["path"]
    fake_demucs(monkeypatch)

    plain = wait_done(mcp, call(mcp, "separate_stems", input=clip, splitter="demucs")["job_id"])
    assert " -n " not in "\n".join(plain["log_tail"]) and "--shifts" not in "\n".join(plain["log_tail"])
    tuned = wait_done(mcp, call(mcp, "separate_stems", input=clip, splitter="demucs", model="htdemucs_ft",
                                shifts=2)["job_id"])
    assert tuned["state"] == "done", tuned
    assert "--two-stems=vocals -n htdemucs_ft --shifts 2 -o" in "\n".join(tuned["log_tail"])
    zero = wait_done(mcp, call(mcp, "separate_stems", input=clip, splitter="demucs", shifts=0)["job_id"])
    assert "--shifts 0" in "\n".join(zero["log_tail"])

    for bad in ({"model": "../evil"}, {"model": "a b"}, {"shifts": -1}, {"shifts": 11}):
        assert "error" in call(mcp, "separate_stems", input=clip, splitter="demucs", **bad), bad


def test_separate_stems_roformer_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("SEPARATOR_CMD", f'"{sys.executable}" "{FAKE}" separator')
    config = make_config(tmp_path, engines=())
    mcp = build_server(config)
    clip = call(mcp, "put_file", name="song.wav", content_base64=WAV)["path"]

    plain = wait_done(mcp, call(mcp, "separate_stems", input=clip)["job_id"])
    assert plain["state"] == "done", plain
    assert [Path(o).name for o in plain["outputs"]] == ["vocals.wav", "no_vocals.wav"]
    log = "\n".join(plain["log_tail"])
    assert "-m model_bs_roformer_ep_317_sdr_12.9755.ckpt --mdxc_overlap 2 --model_file_dir" in log
    assert str(config["workspace"] / "separator-models") in log and "--output_format WAV" in log
    tuned = wait_done(mcp, call(mcp, "separate_stems", input=clip, model="other.ckpt", overlap=8)["job_id"])
    assert "-m other.ckpt --mdxc_overlap 8" in "\n".join(tuned["log_tail"])

    for bad in ({"overlap": 1}, {"overlap": 51}, {"shifts": 2}, {"splitter": "spleeter"},
                {"splitter": "demucs", "overlap": 2}):
        assert "error" in call(mcp, "separate_stems", input=clip, **bad), bad


def test_applio_env_dir_and_command(monkeypatch, tmp_path):
    from music_synth.engines import applio_engine, require_engine

    configured = {"engines": {"applio": {"command": ["C:/old/python.exe", "C:/old/core.py"], "cwd": "C:/old"}}}
    assert applio_engine(configured) == configured["engines"]["applio"]
    monkeypatch.setenv("APPLIO_DIR", "C:\\AI\\Applio")
    python = "env/python.exe" if os.name == "nt" else ".venv/bin/python"
    assert applio_engine(configured) == {  # env wins over config.toml
        "command": [f"C:/AI/Applio/{python}", "C:/AI/Applio/core.py"], "cwd": "C:/AI/Applio"}
    monkeypatch.setenv("APPLIO_CMD", '"C:\\other\\python.exe" "C:\\other\\core.py"')
    assert applio_engine(configured) == {
        "command": ["C:/other/python.exe", "C:/other/core.py"], "cwd": "C:/AI/Applio"}

    clone = tmp_path / "Applio"  # a fake clone: APPLIO_DIR alone configures Applio
    (clone / python).parent.mkdir(parents=True)
    (clone / python).write_text("")
    monkeypatch.delenv("APPLIO_CMD")
    monkeypatch.setenv("APPLIO_DIR", str(clone))
    assert require_engine({}, "applio")["cwd"] == str(clone)



def test_abc_seconds_and_duration_budget():
    from music_synth.yue2 import abc_duration, abc_seconds
    assert abc_seconds(SCORE) == 8.0  # 4 bars of 4/4 at a quarter = 120
    two_voices = ("X:1\nM:3/4\nL:1/8\nQ:1/4=90\nV: Vocal\nV: Ins\nK:G\n% chorus\nV: Vocal\n\"G\"B2 d2 g2|\"D\"a6|\n"
                  "V: Ins\nZ2|\nM:6/8\nV: Vocal\nd3 B3||\n")
    assert abs(abc_seconds(two_voices) - 6) < 1e-9  # Vocal: two 3/4 bars and a 6/8 bar at 90 bpm, 2 s each
    assert abc_seconds("X:1\nM:C\nQ:60\nK:C\nC4 D4|E8\n") == 8.0  # C meter, bare tempo, no closing bar line
    assert abc_seconds("X:1\nK:C\n") == abc_seconds("") == 0
    assert abc_duration(SCORE) == 11  # 8 s + 10% + 2 s, rounded up


def test_audio_to_abc_and_render_from_the_score(tmp_path, monkeypatch):
    out = tmp_path / "share"
    monkeypatch.setenv("OUTPUT_DIR", str(out))
    yue2 = FakeYue2()
    config = make_config(tmp_path, engines=(), yue2_url=yue2.url)
    mcp = build_server(config)
    workspace = config["workspace"]
    song = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=10)["job_id"])
    assert "score" not in song  # no cot sent and the fake plans nothing then

    melody = wait_done(mcp, call(mcp, "audio_to_abc", input=song["job_id"], mode="melody")["job_id"])
    assert melody["state"] == "done", melody
    assert melody["outputs"] == [melody["score"]] and melody["score"].endswith("/out/score.abc")
    assert (workspace / melody["score"]).read_text() == SCORE
    assert b'name="melody_only"' in yue2.transcribes[0] and MP3 in yue2.transcribes[0]  # the song job's audio
    assert [Path(c).name for c in melody["copied_to"]] == [f"{melody['job_id']}-score.abc"]
    full = wait_done(mcp, call(mcp, "audio_to_abc", input=song["outputs"][0])["job_id"])
    assert (workspace / full["score"]).read_text().endswith('"C"') and b"melody_only" not in yue2.transcribes[1]

    # The score sets the length: 8 s of music -> 11 s, and an explicit longer duration still wins.
    job = call(mcp, "generate_song", style="pop", lyrics="", abc=melody["score"], cot="melody", adapter="voice.safetensors",
               title="cover")["job_id"]
    status = wait_done(mcp, job)
    assert yue2.requests[-1] == {"output_format": "mp3", "style": "pop", "lyrics": "", "abc": SCORE, "duration": 11, "cot": "melody",
                                 "adapters": [{"name": "voice.safetensors", "scale": 1.0}]}
    assert (workspace / status["score"]).read_text() == SCORE
    assert sorted(Path(c).name for c in status["copied_to"]) == [f"{job}-cover.abc", f"{job}-cover.json", f"{job}-cover.mp3"]
    wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=40, abc=SCORE)["job_id"])
    assert yue2.requests[-1]["duration"] == 40 and yue2.requests[-1]["abc"] == SCORE

    # cot full with no abc: YuE2 writes the plan, and it is saved next to the song.
    planned = wait_done(mcp, call(mcp, "generate_song", style="pop", lyrics="", duration=10, cot="full")["job_id"])
    assert (workspace / planned["score"]).read_text() == SCORE

    assert "cot must be" in call(mcp, "generate_song", style="pop", lyrics="", duration=10, cot="half")["error"]
    assert "give a duration" in call(mcp, "generate_song", style="pop", lyrics="")["error"]
    assert "no measures" in call(mcp, "generate_song", style="pop", lyrics="", abc="X:1\nK:C\n")["error"]
    assert "mode must be" in call(mcp, "audio_to_abc", input=song["job_id"], mode="drums")["error"]
    assert "outside the workspace" in call(mcp, "generate_song", style="pop", lyrics="", abc="../x.abc")["error"]
    batch = call(mcp, "generate_songs", songs=[{"style": "pop", "abc": SCORE}])
    assert wait_done(mcp, batch["job_ids"][0])["state"] == "done" and yue2.requests[-1]["duration"] == 11


def test_convert_voice_f0_method_index_rate_and_protect(tmp_path):
    mcp = build_server(make_config(tmp_path))
    clip = call(mcp, "put_file", name="singer-clips/01.wav", content_base64=WAV)["path"]
    run_job(mcp, "train_voice", name="singer", clips_dir="inputs/singer-clips", epochs=10)

    def convert_log(**options):
        status = wait_done(mcp, call(mcp, "convert_voice", input=clip, model="singer", **options)["job_id"])
        assert status["state"] == "done", status
        return "\n".join(status["log_tail"])

    plain = convert_log()
    assert "--pitch 0" in plain
    assert not any(flag in plain for flag in ("--f0-method", "--index-rate", "--protect"))
    tuned = convert_log(f0_method="fcpe", index_rate=0.5, protect=0)
    assert "--f0-method fcpe --index-rate 0.5 --protect 0" in tuned
    assert "--f0-method hybrid[crepe+rmvpe]" in convert_log(f0_method="hybrid[crepe+rmvpe]")

    for bad in ({"f0_method": "crepe-tiny"}, {"index_rate": 1.5}, {"index_rate": -0.1}, {"protect": 0.6}):
        assert "error" in call(mcp, "convert_voice", input=clip, model="singer", **bad), bad


def test_applio_runs_from_its_own_folder(tmp_path, monkeypatch):
    from music_synth.engines import applio_engine

    applio = tmp_path / "Applio"
    applio.mkdir()
    shutil.copy(FAKE, applio / "core.py")  # the fake engine, named core.py like Applio's
    command = [sys.executable, str(applio / "core.py"), "applio"]
    config = make_config(tmp_path)
    config["engines"]["applio"]["command"] = command  # config.toml without cwd
    assert applio_engine(config)["cwd"] == str(applio)
    monkeypatch.setenv("APPLIO_CMD", shlex.join(command))  # APPLIO_CMD without APPLIO_DIR
    assert applio_engine({})["cwd"] == str(applio)
    monkeypatch.setenv("APPLIO_CMD", shlex.join([sys.executable, str(FAKE), "applio"]))  # no core.py path: cwd stays as before
    assert "cwd" not in applio_engine({})
    monkeypatch.delenv("APPLIO_CMD")

    mcp = build_server(config)
    clip = call(mcp, "put_file", name="singer-clips/01.wav", content_base64=WAV)["path"]
    trained = wait_done(mcp, call(mcp, "train_voice", name="singer", clips_dir="inputs/singer-clips", epochs=10)["job_id"])
    converted = wait_done(mcp, call(mcp, "convert_voice", input=clip, model="singer", f0_method="fcpe")["job_id"])
    for status in (trained, converted):
        assert status["state"] == "done", status
        runs = [line for line in status["log_tail"] if line.startswith("fake applio")]
        assert runs and all(line.endswith(f" cwd {applio}") for line in runs), status["log_tail"]
    logged = next(line for line in converted["log_tail"] if line.startswith("$ applio ") and " infer " in line)
    paths = [logged.split()[i + 1] for i, arg in enumerate(logged.split())
             if arg in ("--input-path", "--output-path", "--pth-path", "--index-path")]
    assert len(paths) == 4 and all(Path(p).is_absolute() for p in paths), logged


def test_clean_f0_curve():
    np = pytest.importorskip("numpy")
    from music_synth.applio_runner import clean_f0_curve

    nan, inf = float("nan"), float("inf")
    # step 1: non-finite and below the floor become unvoiced
    out = clean_f0_curve([200, nan, 210, inf, 60, 205, 200, 198, 202, 201], f0_floor=75)[0]
    assert out[1] == 0 and out[3] == 0 and out[4] == 0

    # step 2: voiced blips of up to 3 frames go, 4-frame runs stay
    out = clean_f0_curve([0, 300, 300, 0, 0, 300, 300, 300, 300, 0, 250, 250, 250, 0])[0]
    assert list(out[1:3]) == [0, 0]
    assert list(out[5:9]) == [300, 300, 300, 300]
    assert list(out[10:13]) == [0, 0, 0]  # 3 frames: a blip

    # step 3: a phrase-end plunge is trimmed, at most 5 frames
    run = [200.0] * 10 + [60.0] * 3
    out = clean_f0_curve([0, *run, 0])[0]
    assert list(out[11:14]) == [0, 0, 0] and out[10] == 200
    run = [200.0] * 8 + [60.0] * 6  # anchor [end-8:end-4] still mostly 200
    out = clean_f0_curve([0, *run, 0])[0]
    assert list(out[10:15]) == [0, 0, 0, 0, 0] and out[9] == 60  # only 5 trimmed
    run = [200.0] * 10 + [500.0] * 2  # jump up
    out = clean_f0_curve([0, *run, 0])[0]
    assert list(out[11:13]) == [0, 0] and out[10] == 200

    # step 4: a single-frame octave spike between voiced frames is median-filtered
    out = clean_f0_curve([0, 200, 202, 400, 201, 199, 203, 200, 0])[0]
    assert out[3] == 202
    # neighbouring spikes are judged from the original values, not cascaded
    src = np.array([0, 200, 400, 200, 400, 200, 0], dtype=float)
    out = clean_f0_curve(src)[0]
    assert list(out[2:5]) == [200, 400, 200]


def test_convert_voice_f0_options(tmp_path):
    applio = tmp_path / "Applio"
    applio.mkdir()
    shutil.copy(FAKE, applio / "core.py")
    config = make_config(tmp_path)
    config["engines"]["applio"]["command"] = [sys.executable, str(applio / "core.py"), "applio"]
    mcp = build_server(config)
    clip = call(mcp, "put_file", name="singer-clips/01.wav", content_base64=WAV)["path"]
    run_job(mcp, "train_voice", name="singer", clips_dir="inputs/singer-clips", epochs=10)

    def convert_log(**options):
        status = wait_done(mcp, call(mcp, "convert_voice", input=clip, model="singer", **options)["job_id"])
        assert status["state"] == "done", status
        return "\n".join(status["log_tail"])

    for plain in (convert_log(), convert_log(rmvpe_thred=0.03, f0_floor=0, clean_f0=False)):  # runner, but no F0 patch
        assert "applio_runner.py" in plain and "runner core core.py" in plain and "MUSIC_SYNTH_RMVPE_THRED" not in plain

    tuned = convert_log(rmvpe_thred=0.01, f0_floor=90, clean_f0=True, pitch_shift=2)
    assert "applio_runner.py" in tuned and "runner core core.py" in tuned
    assert "'MUSIC_SYNTH_RMVPE_THRED': '0.01'" in tuned
    assert "'MUSIC_SYNTH_F0_FLOOR': '90'" in tuned or "'MUSIC_SYNTH_F0_FLOOR': '90.0'" in tuned
    assert "'MUSIC_SYNTH_CLEAN_F0': '1'" in tuned
    assert "--pitch 2" in tuned

    floor_only = convert_log(f0_floor=80)
    assert "applio_runner.py" in floor_only and "'MUSIC_SYNTH_CLEAN_F0': '0'" in floor_only

    for bad in ({"rmvpe_thred": 1.5}, {"rmvpe_thred": -0.1}, {"f0_floor": -1}):
        assert "error" in call(mcp, "convert_voice", input=clip, model="singer", **bad), bad


def steady(hz, n):
    return [hz + (i % 3) - 1 for i in range(n)]  # slight wobble around hz


def test_clamp_octave_islands():
    pytest.importorskip("numpy")
    from music_synth.applio_runner import clean_f0_curve

    for frames in (13, 25, 42):
        up = [0] * 5 + steady(227, 30) + steady(460, frames) + steady(227, 30) + [0] * 5
        out = clean_f0_curve(up)[0]
        island = out[35:35 + frames]
        assert all(abs(v - 230) < 6 for v in island), (frames, list(island))
        assert all(226 <= v <= 228 for v in out[5:35]) and all(226 <= v <= 228 for v in out[35 + frames:65 + frames])

        down = [0] * 5 + steady(620, 30) + steady(305, frames) + steady(620, 30) + [0] * 5
        out = clean_f0_curve(down)[0]
        island = out[35:35 + frames]
        assert all(abs(v - 610) < 12 for v in island), (frames, list(island))

    # a sustained octave leap stays
    leap = [0] * 5 + steady(227, 40) + steady(454, 40) + [0] * 5
    out = clean_f0_curve(leap)[0]
    assert all(226 <= v <= 228 for v in out[5:45]) and all(453 <= v <= 455 for v in out[45:85])

    # the default max is 80 frames: 63 frames are clamped, an island longer than 80 stays
    for frames, clamped in ((63, True), (90, False)):
        long = [0] * 5 + steady(227, 30) + steady(454, frames) + steady(227, 30) + [0] * 5
        out = clean_f0_curve(long)[0]
        island = out[35:35 + frames]
        if clamped:
            assert all(abs(v - 227) < 6 for v in island), list(island)
        else:
            assert all(453 <= v <= 455 for v in island)

    # octave_clamp_max_frames=0 turns the clamp off
    up = [0] * 5 + steady(227, 30) + steady(460, 25) + steady(227, 30) + [0] * 5
    out, islands, frames = clean_f0_curve(up, max_frames=0)
    assert all(459 <= v <= 461 for v in out[35:60]) and (islands, frames) == (0, 0)
    assert clean_f0_curve(up)[1:] == (1, 25)


def test_clamp_single_sided_context():
    pytest.importorskip("numpy")
    from music_synth.applio_runner import clean_f0_curve

    # a flip before silence, whose voiced side is backed by more voiced frames across a breath
    tail = [0] * 5 + steady(227, 20) + [0] * 10 + steady(227, 20) + steady(454, 33) + [0] * 20
    head = [0] * 20 + steady(454, 33) + steady(227, 20) + [0] * 10 + steady(227, 20) + [0] * 5
    out = clean_f0_curve(tail)[0]  # default: single-sided
    assert all(abs(v - 227) < 6 for v in out[55:88]), list(out[55:88])
    out = clean_f0_curve(head)[0]
    assert all(abs(v - 227) < 6 for v in out[20:53]), list(out[20:53])
    out = clean_f0_curve(tail, single_sided=False)[0]  # old behavior: needs both sides
    assert all(453 <= v <= 455 for v in out[55:88])
    out = clean_f0_curve(head, single_sided=False)[0]
    assert all(453 <= v <= 455 for v in out[20:53])

    # unbacked: the only voiced side is itself next to silence, so which part is flipped is a guess; left alone
    tail = [0] * 5 + steady(227, 30) + steady(454, 25) + [0] * 20
    out = clean_f0_curve(tail)[0]
    assert all(226 <= v <= 228 for v in out[5:35]) and all(453 <= v <= 455 for v in out[35:60])

    # a smaller context window cannot see voiced frames past a long breath
    gap = [0] * 5 + steady(227, 30) + [0] * 30 + steady(454, 20) + steady(227, 30) + [0] * 5
    assert all(abs(v - 227) < 6 for v in clean_f0_curve(gap)[0][65:85])
    assert all(453 <= v <= 455 for v in clean_f0_curve(gap, context_frames=10)[0][65:85])


def test_f0_ceiling():
    pytest.importorskip("numpy")
    from music_synth.applio_runner import apply_f0_fixes, clean_f0_curve

    out = clean_f0_curve([0, *steady(200, 6), 900, 901, *steady(200, 6), 1100, 1100, *steady(200, 6), 0], f0_ceiling=800)[0]
    assert out[7] == 0 and out[8] == 0 and out[15] == 0 and out[16] == 0 and 199 <= out[1] <= 201 and 199 <= out[20] <= 201
    assert 899 <= clean_f0_curve([0, *steady(200, 6), 900, 901, *steady(200, 6), 0])[0][7] <= 901  # off by default
    out, applied = apply_f0_fixes([200, 500], [[0, 0.01, 2.0]], ceiling=300)
    assert list(out) == [0, 0] and applied == 1  # 400 is above the ceiling


def test_f0_octave_fixes():
    np = pytest.importorskip("numpy")
    from music_synth.applio_runner import apply_f0_fixes, clean_f0_curve

    # 100 frames per second; unvoiced frames stay 0, frames outside the range stay
    curve = [200.0] * 100 + [0.0] * 10 + [300.0] * 100
    out, applied = apply_f0_fixes(curve, [[0.50, 0.70, 2.0], [1.20, 1.50, 0.5]])
    assert applied == 2
    assert all(v == 200 for v in out[:50]) and all(v == 400 for v in out[50:70])
    assert all(v == 200 for v in out[70:100]) and all(v == 0 for v in out[100:110])
    assert all(v == 300 for v in out[110:120]) and all(v == 150 for v in out[120:150])
    assert all(v == 300 for v in out[150:])

    # a manual fix is not undone by the auto clamp: cleanup first, fixes last
    up = np.array([0] * 5 + steady(227, 30) + steady(454, 25) + steady(227, 30) + [0] * 5, dtype=float)
    cleaned = clean_f0_curve(up)[0]
    fixed, _ = apply_f0_fixes(cleaned, [[0.35, 0.60, 2.0]])
    assert all(abs(v - 454) < 12 for v in fixed[35:60]), list(fixed[35:60])


def test_convert_voice_f0_clamp_options(tmp_path):
    applio = tmp_path / "Applio"
    applio.mkdir()
    shutil.copy(FAKE, applio / "core.py")
    config = make_config(tmp_path)
    config["engines"]["applio"]["command"] = [sys.executable, str(applio / "core.py"), "applio"]
    mcp = build_server(config)
    clip = call(mcp, "put_file", name="singer-clips/01.wav", content_base64=WAV)["path"]
    run_job(mcp, "train_voice", name="singer", clips_dir="inputs/singer-clips", epochs=10)

    def convert_log(**options):
        status = wait_done(mcp, call(mcp, "convert_voice", input=clip, model="singer", **options)["job_id"])
        assert status["state"] == "done", status
        return "\n".join(status["log_tail"])

    defaults = dict(octave_clamp_max_frames=80, octave_clamp_context_frames=60, octave_clamp_single_sided=True,
                    f0_ceiling=0, f0_octave_fixes=None)
    defaults_log = convert_log(**defaults)  # runner, but no F0 patch
    assert "applio_runner.py" in defaults_log and "MUSIC_SYNTH_OCTAVE_CLAMP_MAX_FRAMES" not in defaults_log

    tuned = convert_log(clean_f0=True, octave_clamp_max_frames=0, octave_clamp_context_frames=40,
                        octave_clamp_single_sided=False)
    assert "'MUSIC_SYNTH_OCTAVE_CLAMP_MAX_FRAMES': '0'" in tuned
    assert "'MUSIC_SYNTH_OCTAVE_CLAMP_CONTEXT_FRAMES': '40'" in tuned
    assert "'MUSIC_SYNTH_OCTAVE_CLAMP_SINGLE_SIDED': '0'" in tuned

    ceiling = convert_log(f0_ceiling=800)  # runs the runner even with clean_f0 off
    assert "applio_runner.py" in ceiling and "'MUSIC_SYNTH_F0_CEILING': '800.0'" in ceiling
    assert "'MUSIC_SYNTH_CLEAN_F0': '0'" in ceiling
    fixes = convert_log(f0_octave_fixes=[[39.3, 39.7, 0.5], [61.35, 61.65, 2]])
    assert "'MUSIC_SYNTH_F0_OCTAVE_FIXES': '[[39.3, 39.7, 0.5], [61.35, 61.65, 2.0]]'" in fixes

    for bad in ({"octave_clamp_max_frames": -1}, {"octave_clamp_context_frames": 0}, {"f0_ceiling": -1},
                {"f0_floor": 500, "f0_ceiling": 400}, {"f0_octave_fixes": [[1, 2]]}, {"f0_octave_fixes": [[2, 1, 2]]},
                {"f0_octave_fixes": [[-1, 1, 2]]}, {"f0_octave_fixes": [[0, 1, 0]]}, {"f0_octave_fixes": [[0, 1, 8]]},
                {"f0_octave_fixes": [[0, 1, "x"]]}, {"f0_octave_fixes": "0,1,2"}):
        assert "error" in call(mcp, "convert_voice", input=clip, model="singer", **bad), bad
    assert "error" not in call(mcp, "convert_voice", input=clip, model="singer", octave_clamp_max_frames=0,
                              f0_floor=100, f0_ceiling=900)


def test_runner_f0_hook_log_and_order():
    np = pytest.importorskip("numpy")
    from music_synth.applio_runner import patch_rmvpe

    up = np.array([0] * 5 + steady(227, 30) + steady(454, 25) + steady(227, 30) + [0] * 5)

    class FakeRMVPE:
        def get_f0(self, x, filter_radius=0.03):
            return up.copy()

    import contextlib
    import io

    class FakePipeline:  # calls RMVPE.get_f0 on audio padded by t_pad samples, like Applio's pipeline
        t_pad, sample_rate = 16000, 16000

        def __init__(self, rmvpe):
            self.rmvpe = rmvpe

        def get_f0(self):
            return self.rmvpe.get_f0(None)

    def run(pipeline=True, **kwargs):
        cls = type("R", (FakeRMVPE,), {})
        patch_rmvpe(cls, 0.03, **kwargs)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            f0 = FakePipeline(cls()).get_f0() if pipeline else cls().get_f0(None)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            f0 = cls().get_f0(None)
        return f0, out.getvalue()

    f0, log = run(clean=True, f0_floor=0.0)
    assert log == "[f0] cleanup on, clamped 1 island(s) (25 frames), manual fixes applied: 0/0\n"
    assert all(abs(v - 227) < 6 for v in f0[35:60])

    # manual fix last: it puts the island back up, the clamp does not undo it
    # the curve is shorter than the 1 s pad, so this fix lands past its end and changes nothing
    f0, log = run(clean=True, f0_floor=0.0, fixes=[[0.35, 0.60, 2.0]])
    assert "manual fixes applied: 0/1 (offset 1.00 s)" in log and all(abs(v - 227) < 6 for v in f0[35:60])

    # cleanup off: no clamp, but ceiling and fixes still apply
    f0, log = run(clean=False, f0_floor=0.0, f0_ceiling=400.0, fixes=[[0.0, 0.2, 0.5]])
    assert log == "[f0] cleanup off, clamped 0 island(s) (0 frames), manual fixes applied: 0/1 (offset 1.00 s)\n"

    # no pipeline on the stack: falls back to a 1 s pad
    f0, log = run(pipeline=False, clean=False, f0_floor=0.0, fixes=[[0.0, 0.2, 0.5]])
    assert "(offset 1.00 s)" in log


def test_f0_octave_fixes_pad_offset():
    np = pytest.importorskip("numpy")
    from music_synth.applio_runner import apply_f0_fixes

    # 1 s pad = 100 frames: input time T is frame T*100 + 100
    curve = [200.0] * 400
    out, applied = apply_f0_fixes(curve, [[0.50, 0.70, 0.5]], offset_s=1.0)
    assert applied == 1
    assert all(v == 200 for v in out[:150]) and all(v == 100 for v in out[150:170])
    assert all(v == 200 for v in out[170:])
    assert all(v == 200 for v in out[50:70])  # the un-offset position is untouched

    # past the end of the curve: clamped, nothing breaks
    out, applied = apply_f0_fixes(curve, [[2.95, 3.50, 2.0], [5.0, 6.0, 2.0]], offset_s=1.0)
    assert applied == 1 and all(v == 400 for v in out[395:]) and all(v == 200 for v in out[:395])


class FakeK32:  # like kernel32: functions it does not define are plain attributes, not auto-created
    pass


def test_cpu_cap_setting(tmp_path, monkeypatch):
    assert Yue2({}, tmp_path / "yue2.log").cpu_cap == 80
    assert Yue2({"yue2": {"cpu_cap": 50}}, tmp_path / "yue2.log").cpu_cap == 50
    for value in (0, 100, "0", "100"):
        assert Yue2({"yue2": {"cpu_cap": value}}, tmp_path / "yue2.log").cpu_cap == int(value)
    monkeypatch.setenv("YUE2_CPU_CAP", "60")
    assert Yue2({"yue2": {"cpu_cap": 50}}, tmp_path / "yue2.log").cpu_cap == 60  # env wins
    for bad in (-1, 101, "abc", 80.5, True):
        monkeypatch.setenv("YUE2_CPU_CAP", str(bad)) if isinstance(bad, str) else monkeypatch.delenv("YUE2_CPU_CAP", raising=False)
        with pytest.raises(ValueError, match="YUE2_CPU_CAP"):
            Yue2({"yue2": {"cpu_cap": bad}}, tmp_path / "yue2.log")


def test_autostart_uses_below_normal_priority(tmp_path, monkeypatch):
    import subprocess
    from music_synth import yue2 as yue2_module

    exe = tmp_path / "build" / "Release" / "yue-server.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    yue = Yue2({"yue2": {"dir": str(tmp_path), "autostart": True, "cpu_cap": 70}}, tmp_path / "yue2.log")
    monkeypatch.setattr(yue, "healthy", lambda: False)
    monkeypatch.setattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x4000, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    calls, tied = {}, []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: calls.update(kw) or SimpleNamespace(poll=lambda: 0))
    monkeypatch.setattr(yue2_module, "os", SimpleNamespace(**{**vars(os), "name": "nt"}))
    monkeypatch.setattr(yue2_module, "_kill_with_us", lambda proc, cpu_cap: tied.append(cpu_cap))
    yue.start()
    assert calls["creationflags"] == 0x08000000 | 0x4000
    assert tied == [70]


def test_kill_with_us_sets_cpu_hard_cap(monkeypatch):
    from ctypes import wintypes
    from music_synth.yue2 import _kill_with_us

    for cap, expected in ((80, [(5, 8000)]), (50, [(5, 5000)]), (0, []), (100, [])):
        sets = []

        def set_info(job, cls, ptr, size, sets=sets):
            if cls == 15:
                word = wintypes.DWORD  # 4 bytes on Windows, 8 on 64-bit Linux
                words = (word * 2).from_address(ctypes.addressof(ptr._obj))
                assert size == 2 * ctypes.sizeof(word)
                sets.append(tuple(words))
            return 1

        k32 = FakeK32()
        k32.CreateJobObjectW, k32.SetInformationJobObject = lambda a, b: 123, set_info
        k32.AssignProcessToJobObject = lambda job, proc: 1
        monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: k32, raising=False)
        _kill_with_us(SimpleNamespace(_handle=7), cap)
        assert sets == expected


def test_cpu_threads_setting(tmp_path, monkeypatch):
    from music_synth.engines import cpu_threads

    monkeypatch.delenv("MUSIC_SYNTH_CPU_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    assert cpu_threads({}) == 6
    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    assert cpu_threads({}) == 1
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert cpu_threads({}) == 1
    applio = {"engines": {"applio": {"cpu_threads": 3}}}
    assert cpu_threads(applio) == 3
    assert cpu_threads(applio, 0) == 0  # uncapped
    assert cpu_threads(applio, 5) == 5
    monkeypatch.setenv("MUSIC_SYNTH_CPU_THREADS", "4")
    assert cpu_threads(applio) == 4  # env wins over config
    assert cpu_threads(applio, 2) == 2  # the call wins over env
    monkeypatch.delenv("MUSIC_SYNTH_CPU_THREADS")
    assert cpu_threads({"engines": {"applio": {"cpu_threads": "0"}}}) == 0
    for bad in (-1, "-2", "abc", 2.5, True):
        with pytest.raises(ValueError, match="cpu_threads"):
            cpu_threads({}, bad)
    monkeypatch.setenv("MUSIC_SYNTH_CPU_THREADS", "-1")
    with pytest.raises(ValueError, match="MUSIC_SYNTH_CPU_THREADS"):
        cpu_threads({})


def test_convert_voice_cpu_threads_env_and_priority(tmp_path, monkeypatch):
    import subprocess
    from music_synth import engines

    monkeypatch.delenv("MUSIC_SYNTH_CPU_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    applio = tmp_path / "Applio"
    applio.mkdir()
    shutil.copy(FAKE, applio / "core.py")
    config = make_config(tmp_path)
    config["engines"]["applio"]["command"] = [sys.executable, str(applio / "core.py"), "applio"]
    mcp = build_server(config)
    clip = call(mcp, "put_file", name="singer-clips/01.wav", content_base64=WAV)["path"]
    run_job(mcp, "train_voice", name="singer", clips_dir="inputs/singer-clips", epochs=10)

    launches = []
    real_popen = subprocess.Popen

    def spy_popen(command, **kwargs):
        launches.append((list(map(str, command)), dict(kwargs)))
        kwargs.pop("creationflags", None)  # Windows-only argument
        return real_popen(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy_popen)
    monkeypatch.setattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x4000, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)

    def convert(**options):
        launches.clear()
        status = wait_done(mcp, call(mcp, "convert_voice", input=clip, model="singer", **options)["job_id"])
        assert status["state"] == "done", status
        [(command, kwargs)] = [launch for launch in launches if any("core.py" in arg for arg in launch[0])]
        assert any(arg.endswith("applio_runner.py") for arg in command)
        return "\n".join(status["log_tail"]), kwargs

    thread_vars = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    log, kwargs = convert()  # default: half of 8 cores, even with default F0 options
    assert "'MUSIC_SYNTH_CPU_THREADS': '4'" in log
    assert all(kwargs["env"][name] == "4" for name in thread_vars)
    assert kwargs["creationflags"] == 0x08000000  # not Windows here: no priority flag

    monkeypatch.setattr(engines, "sys", SimpleNamespace(platform="win32"))
    log, kwargs = convert(cpu_threads=2)
    assert "'MUSIC_SYNTH_CPU_THREADS': '2'" in log and all(kwargs["env"][name] == "2" for name in thread_vars)
    assert kwargs["creationflags"] == 0x08000000 | 0x4000

    log, kwargs = convert(cpu_threads=0)  # uncapped: no thread env vars, still below-normal priority
    assert "'MUSIC_SYNTH_CPU_THREADS': '0'" in log
    assert all(kwargs["env"].get(name) == os.environ.get(name) for name in thread_vars)  # left as inherited
    assert kwargs["creationflags"] == 0x08000000 | 0x4000

    for bad in (-1, 1.5):  # the MCP schema already rejects true as a non-integer
        assert "error" in call(mcp, "convert_voice", input=clip, model="singer", cpu_threads=bad), bad


def test_applio_runner_limits_threads_and_logs_device(monkeypatch, capsys):
    import ctypes
    from music_synth import applio_runner

    calls = []
    torch = SimpleNamespace(__version__="2.5.0", set_num_threads=lambda n: calls.append(("torch", n)),
                            cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "Test GPU",
                                                 device_count=lambda: 1))
    faiss = SimpleNamespace(omp_set_num_threads=lambda n: calls.append(("faiss", n)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "faiss", faiss)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)

    monkeypatch.delenv("MUSIC_SYNTH_CPU_THREADS", raising=False)
    applio_runner.limit_cpu_threads()
    assert calls == [("torch", 4), ("faiss", 4)]
    calls.clear()
    monkeypatch.setenv("MUSIC_SYNTH_CPU_THREADS", "0")
    applio_runner.limit_cpu_threads()
    assert calls == []
    monkeypatch.setenv("MUSIC_SYNTH_CPU_THREADS", "3")
    applio_runner.limit_cpu_threads()
    assert calls == [("torch", 3), ("faiss", 3)]

    monkeypatch.setitem(sys.modules, "torch", None)  # import fails: must not raise
    monkeypatch.setitem(sys.modules, "faiss", None)
    applio_runner.limit_cpu_threads()
    applio_runner.log_device()
    assert "[device] cuda=False device=unknown" in capsys.readouterr().out

    monkeypatch.setitem(sys.modules, "torch", torch)
    applio_runner.log_device()
    assert capsys.readouterr().out.strip() == "[device] cuda=True device=Test GPU count=1 torch=2.5.0"

    masks = []
    kernel32 = FakeK32()
    kernel32.GetCurrentProcess = lambda: 99

    def get_mask(process, current, system):
        current._obj.value = 0b11111100  # cores 0 and 1 not allowed
        return 1

    kernel32.GetProcessAffinityMask = get_mask
    kernel32.SetProcessAffinityMask = lambda process, mask: masks.append(mask) or 1
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel32), raising=False)
    monkeypatch.setattr(applio_runner, "sys", SimpleNamespace(**{**vars(sys), "platform": "win32"}))
    monkeypatch.setitem(sys.modules, "faiss", faiss)
    applio_runner.limit_cpu_threads()
    assert masks == [0b00011100]  # the first 3 allowed cores: 2, 3, 4

    kernel32.SetProcessAffinityMask = lambda process, mask: 0  # failure only warns
    applio_runner.limit_cpu_threads()
    assert "[cpu] could not set CPU affinity" in capsys.readouterr().out
