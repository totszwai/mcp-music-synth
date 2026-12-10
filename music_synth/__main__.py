import argparse
import os
import socket
from pathlib import Path

from .server import build_server, load_config


def default_config() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "music-synth" / "config.toml"


def main() -> None:
    parser = argparse.ArgumentParser(prog="mcp-music-synth", description="Music synthesizer MCP server.")
    parser.add_argument("--config", help="config.toml to read (default: $MUSIC_SYNTH_CONFIG, else config.toml in the"
                        " user config dir: %%APPDATA%%\\music-synth on Windows, $XDG_CONFIG_HOME/music-synth or"
                        " ~/.config/music-synth elsewhere)")
    parser.add_argument("--http", metavar="HOST[:PORT]", help="serve streamable HTTP instead of stdio")
    args = parser.parse_args()

    config = load_config(args.config or os.environ.get("MUSIC_SYNTH_CONFIG") or default_config())
    if not args.http:
        build_server(config).run()
        return
    host, _, port = args.http.partition(":")
    port = int(port or config.get("http_port", 8765))
    link_host = socket.gethostname() if host in ("", "0.0.0.0") else host
    public_url = config.get("public_url") or f"http://{link_host}:{port}"
    build_server(config, public_url=public_url).run("streamable-http", host=host or "0.0.0.0", port=port)


if __name__ == "__main__":
    main()
