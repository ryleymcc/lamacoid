# Lamacoid Generator

Create 3MF signs and round valve tags on Windows. Preview single labels, numbered runs, or pasted lists and open them in Bambu Studio.

## Run on Windows

Download [LamacoidGenerator.exe](https://github.com/ryleymcc/lamacoid/releases/latest/download/LamacoidGenerator.exe) to a writable folder and launch it. Keep the console open while using the browser window. Close the console to stop the app.

The app displays its version and checks GitHub on startup and hourly. Click **Check for updates** beside the version to check again. Open **Changelog** to review changes. Save any settings you want to keep before clicking **Update**. The progress bar shows the percentage and megabytes downloaded. The Windows app verifies the download against GitHub’s SHA-256 digest, replaces its EXE, and restarts. Saved templates live in `lamacoid_templates.json` alongside the EXE.

## Development and releases

Use Python 3.12 and PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe launcher.py
.\build_exe.ps1
```

For a release, update `VERSION` in `updater.py` and prepend a matching `## vX.Y.Z` entry in [CHANGELOG.md](CHANGELOG.md). Commit and push the changes, then push the matching Git tag or run **Windows release** from GitHub Actions on that commit. The workflow builds and tests the EXE before publishing it with the new changelog entry.
