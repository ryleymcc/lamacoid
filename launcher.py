from __future__ import annotations

import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from updater import VERSION


def _resource_path(relative: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / relative


def _find_free_port(preferred: int = 8501) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 50)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _open_browser_when_ready(url: str, health_url: str) -> None:
    for _ in range(120):
        try:
            with urllib.request.urlopen(health_url, timeout=1) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.5)


def main() -> None:
    if sys.argv[1:] == ["--version"]:
        print(VERSION)
        return

    # Ensure Streamlit never tries to enter dev mode when frozen
    os.environ["STREAMLIT_GLOBAL_DEVELOPMENT_MODE"] = "false"

    app_script = _resource_path("limacoid_app.py")
    if not app_script.exists():
        print(f"ERROR: Could not find bundled app script at {app_script}", file=sys.stderr)
        sys.exit(1)

    if sys.argv[1:] == ["--smoke-test"]:
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(app_script), default_timeout=90).run()
        if app.exception or app.error or not app.get("download_button"):
            raise RuntimeError(f"Preview failed: {app.exception} {app.error}")
        print(f"Lamacoid {VERSION} generated a preview.")
        return

    port = _find_free_port(8501)
    url = f"http://127.0.0.1:{port}"
    health_url = f"{url}/_stcore/health"

    print(f"Starting Lamacoid 3MF Generator v{VERSION} at {url} ...")
    print("Close this window to stop the application.")

    if os.environ.get("LAMACOID_NO_BROWSER") != "1":
        threading.Thread(
            target=_open_browser_when_ready,
            args=(url, health_url),
            daemon=True,
        ).start()

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit",
        "run",
        str(app_script),
        "--global.developmentMode=false",
        "--server.headless=true",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--browser.gatherUsageStats=false",
        "--server.fileWatcherType=none",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
