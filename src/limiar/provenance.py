"""Rastreabilidade: versão do código que gerou um resultado (Art. 6)."""

from __future__ import annotations

import subprocess

from limiar.settings import REPO_ROOT


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, cwd=REPO_ROOT,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconhecido"
