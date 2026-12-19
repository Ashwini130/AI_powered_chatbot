from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


_RELAUNCH_ENV = "AGENTICAI_USING_PROJECT_VENV"


def _get_venv_python(project_root: Path) -> Path:
    if os.name == "nt":
        return project_root / ".venv" / "Scripts" / "python.exe"
    return project_root / ".venv" / "bin" / "python"


def relaunch_with_project_venv(project_root: Path) -> None:
    if os.getenv(_RELAUNCH_ENV) == "1":
        return

    venv_python = _get_venv_python(project_root)
    if not venv_python.exists():
        return

    current_python = Path(sys.executable).resolve()
    target_python = venv_python.resolve()
    if current_python == target_python:
        return

    env = os.environ.copy()
    env[_RELAUNCH_ENV] = "1"
    result = subprocess.run(
        [str(target_python), *sys.argv],
        cwd=str(project_root),
        env=env,
        check=False,
    )
    raise SystemExit(result.returncode)
