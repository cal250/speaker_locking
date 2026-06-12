"""Serve the MQTT dashboard over HTTP (no browser auto-open)."""
from __future__ import annotations

import argparse
import sys
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import get_dashboard_host, get_dashboard_port, get_mqtt_websocket_port

DASHBOARD_DIR = REPO_ROOT / "dashboard"


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DASHBOARD_DIR), **kwargs)

    def log_message(self, format: str, *args) -> None:
        sys.stdout.write("[dashboard] %s - %s\n" % (self.address_string(), format % args))
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve FaceLocking MQTT dashboard over HTTP.")
    parser.add_argument("--host", default=get_dashboard_host(), help="Bind address.")
    parser.add_argument("--port", type=int, default=get_dashboard_port(), help="HTTP port.")
    args = parser.parse_args()

    if not (DASHBOARD_DIR / "index.html").is_file():
        raise SystemExit(f"Dashboard not found: {DASHBOARD_DIR / 'index.html'}")

    server = ThreadingHTTPServer((args.host, int(args.port)), DashboardHandler)
    ws_port = get_mqtt_websocket_port()
    url = f"http://{args.host}:{args.port}/"
    print(f"Dashboard URL: {url}")
    print(f"MQTT WebSocket (in dashboard): ws://127.0.0.1:{ws_port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
