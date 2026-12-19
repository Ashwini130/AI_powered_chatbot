from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from app.runtime import relaunch_with_project_venv


def test_relaunch_with_project_venv_hands_off_to_venv(tmp_path):
    project_root = tmp_path
    venv_python = project_root / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")

    with patch.object(sys, "executable", str(project_root / "global-python.exe")), \
         patch.object(sys, "argv", ["run.py"]), \
         patch("app.runtime.os.environ", {}, create=True), \
         patch("app.runtime.os.name", "nt"), \
         patch("app.runtime.subprocess.run", return_value=subprocess.CompletedProcess(["run.py"], 0)) as run_mock:
        with pytest.raises(SystemExit) as exc:
            relaunch_with_project_venv(project_root)

    assert exc.value.code == 0
    run_mock.assert_called_once()


def test_relaunch_with_project_venv_skips_when_already_in_venv(tmp_path):
    project_root = tmp_path
    venv_python = project_root / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")

    with patch.object(sys, "executable", str(venv_python.resolve())), \
         patch("app.runtime.os.environ", {}, create=True), \
         patch("app.runtime.os.name", "nt"), \
         patch("app.runtime.subprocess.run") as run_mock:
        relaunch_with_project_venv(project_root)

    run_mock.assert_not_called()
