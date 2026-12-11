"""Stand-in for yue-server: /health, /synth, /job. Importable for tests, or run as a script like the real binary."""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

MP3 = b"ID3\r\n\r\n\x00\xff--" * 3  # binary, with CRLFs and dashes inside
WAV = b"RIFF\x00\x00\x00\x00WAVEfmt "
BOUNDARY = "yue2-batch-boundary"


def result_body(wav: bool = False) -> bytes:
    audio = (b"audio/wav", WAV) if wav else (b"audio/mpeg", MP3)
    parts = [(b"application/json", b'{"seed":11,"lm_seed":22}'), audio, (b"application/octet-stream", b"\0\0\0\0"),
             (b"application/json", b'{"seed":2}'), (b"audio/mpeg", b"second track")]
    return b"".join(b"--" + BOUNDARY.encode() + b"\r\nContent-Type: " + kind + b"\r\n\r\n" + data + b"\r\n"
                    for kind, data in parts) + b"--" + BOUNDARY.encode() + b"--\r\n"


class FakeYue2(ThreadingHTTPServer):
    def __init__(self, host: str = "127.0.0.1", port: int = 0, fail: bool = False):
        super().__init__((host, port), Handler)
        self.fail, self.requests, self.polls, self.format = fail, [], 0, "mp3"
        self.jobs: dict[str, bool] = {}  # job id -> fails
        self.hold, self.cancels, self.refuse_cancel = False, [], False  # hold: jobs stay running until cancelled
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url, srv = urlparse(self.path), self.server
        query = parse_qs(url.query)
        if url.path == "/health":
            self.send(200, b'{"status":"ok"}')
        elif url.path == "/job" and "result" in query:
            wav = srv.format.startswith("wav")
            self.send(200, result_body(wav), f"multipart/mixed; boundary={BOUNDARY}")
        elif url.path == "/job":
            srv.polls += 1
            if srv.hold:
                status = "cancelled" if query.get("id", [""])[0] in srv.cancels else "running"
                return self.send(200, json.dumps({"status": status}).encode())
            fail = srv.jobs.get(query.get("id", [""])[0], srv.fail)
            status = "running" if srv.polls < 2 else "failed" if fail else "done"
            self.send(200, json.dumps({"status": status}).encode())
        else:
            self.send(404, b'{"error":"not found"}')

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if urlparse(self.path).path == "/synth":
            request = json.loads(body)
            if not (request.get("style") or request.get("lyrics")):
                return self.send(400, b'{"error":"style or lyrics required"}')
            if request.get("output_format", "mp3") not in ("mp3", "wav16", "wav24", "wav32"):
                return self.send(400, b'{"error":"unknown output format"}')
            self.server.format = request.get("output_format", "mp3")
            self.server.requests.append(request)
            job_id = f"job{len(self.server.requests)}"
            self.server.jobs[job_id] = self.server.fail or request.get("style") == "fail"
            self.send(200, json.dumps({"id": job_id}).encode())
        elif urlparse(self.path).path == "/job":
            query = parse_qs(urlparse(self.path).query)
            if srv_refuse := self.server.refuse_cancel:
                return self.send(500, b'{"error":"nope"}')
            if "cancel" in query:
                self.server.cancels.append(query.get("id", [""])[0])
            self.send(200, b'{"status":"running"}')
        else:
            self.send(200, b'{"status":"cancelled"}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8087)
    parser.add_argument("--model")
    parser.add_argument("--adapters")
    args, _ = parser.parse_known_args()
    print("fake yue-server", args, flush=True)
    server = FakeYue2(args.host, args.port)
    threading.Event().wait()
