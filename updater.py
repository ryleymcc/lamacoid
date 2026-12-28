"""GitHub Releases client and Windows update handoff for the bundled launcher."""
from __future__ import annotations

import _thread
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

VERSION = "1.1.1"
REPOSITORY = "ryleymcc/lamacoid"
RELEASES = f"https://github.com/{REPOSITORY}/releases"
LATEST_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
ASSET_NAME = "LamacoidGenerator.exe"
_install_lock = threading.Lock()


@dataclass(frozen=True)
class Release:
    tag: str
    notes: str
    size: int
    digest: str

    @property
    def url(self) -> str:
        return f"{RELEASES}/download/{self.tag}/{ASSET_NAME}"


def parse_release(data: dict) -> Release | None:
    tag = data.get("tag_name")
    if data.get("draft") or data.get("prerelease"):
        return None
    if not isinstance(tag, str) or not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ValueError("Unexpected GitHub version tag.")
    if tuple(map(int, tag[1:].split("."))) <= tuple(map(int, VERSION.split("."))):
        return None

    for asset in data.get("assets", []):
        if asset.get("name") == ASSET_NAME and asset.get("state") == "uploaded":
            digest = asset.get("digest") or ""
            size = asset.get("size")
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest) or not isinstance(size, int) or size <= 0:
                raise ValueError("Release verification details are missing.")
            return Release(tag, data.get("body") or "See the release on GitHub.", size, digest[7:])
    raise ValueError("The Windows release is missing its EXE.")


def check_for_update() -> Release | None:
    request = urllib.request.Request(LATEST_API, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": f"LamacoidGenerator/{VERSION}",
    })
    with urllib.request.urlopen(request, timeout=4) as response:
        return parse_release(json.load(response))


def download_verified(
    release: Release, directory: Path, on_progress: Callable[[int], None] | None = None,
) -> Path:
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".lamacoid-", suffix=".tmp", delete=False) as file:
        path = Path(file.name)
    try:
        digest = hashlib.sha256()
        with urllib.request.urlopen(release.url, timeout=45) as response, path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                if output.tell() + len(chunk) > release.size:
                    raise ValueError("The download exceeds its expected size.")
                output.write(chunk)
                digest.update(chunk)
                if on_progress is not None:
                    on_progress(output.tell())
            if output.tell() != release.size or digest.hexdigest() != release.digest:
                raise ValueError("The download failed verification. Please retry.")
        return path
    except BaseException:
        # Streamlit may interrupt progress callbacks with a rerun or stop.
        path.unlink(missing_ok=True)
        raise


def install_update(
    release: Release,
    on_progress: Callable[[int], None] | None = None,
    on_verified: Callable[[], None] | None = None,
) -> None:
    """Start an independent helper, then request a graceful Streamlit shutdown."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        raise RuntimeError("Automatic installation requires the Windows EXE.")
    if not _install_lock.acquire(blocking=False):
        raise RuntimeError("An update is already in progress.")
    staged = None
    try:
        target = Path(sys.executable)
        script = Path(__file__).with_name("update.ps1").read_text(encoding="utf-8")
        powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        staged = download_verified(release, target.parent, on_progress)
        if on_verified is not None:
            on_verified()
        env = dict(os.environ, LAMACOID_TARGET=str(target), LAMACOID_STAGED=str(staged),
                   LAMACOID_HASH=release.digest, LAMACOID_PID=str(os.getpid()),
                   PYINSTALLER_RESET_ENVIRONMENT="1")
        # Pass paths as data. The helper must outlive the one-file extraction directory.
        subprocess.Popen(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command", script],
            cwd=target.parent, env=env, creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except BaseException:
        _install_lock.release()
        if staged is not None:
            staged.unlink(missing_ok=True)
        raise
    _thread.interrupt_main(signal.SIGTERM)
