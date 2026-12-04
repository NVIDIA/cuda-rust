#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the shared cute-rs-preview/.venv before CuTeDSL comparison runs.

Only that gitignored virtualenv is managed, from cute-rs-preview/requirements.txt.
Successful setup prints the virtualenv Python path to stdout; progress and
package-manager output go to stderr so JSON and benchmark stdout stay clean.
"""

import fcntl
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys


_PROBE = """
import cutlass
import cutlass.cute
from cuda.bindings import driver
import numpy
import torch
if torch.version.cuda is None:
    raise RuntimeError("CUDA-enabled PyTorch is required; the installed wheel is CPU-only")
"""
"""Verify imports and CUDA wheel build metadata without initializing a GPU context."""


def probe(python: Path, directory: Path) -> subprocess.CompletedProcess[str]:
    """Run a CPU-only import check inside the managed virtualenv without touching CUDA devices."""
    return subprocess.run(
        [str(python), "-c", _PROBE],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
    )


def install(command: list[str]) -> None:
    """Execute a venv or package-manager command while routing progress output to stderr."""
    subprocess.run(command, check=True, stdout=sys.stderr)


def ensure_environment(preview_dir: Path | None = None) -> Path:
    """Create or repair cute-rs-preview/.venv, serialize concurrent callers, and cache via SHA-256.

    An exclusive file lock on `.venv/.setup.lock` serializes concurrent invocations and
    releases automatically on exit. `.requirements.sha256` is written atomically only after
    installation and the import probe both succeed.
    """
    preview = (Path(preview_dir) if preview_dir is not None else Path(__file__).resolve().parent).resolve()
    requirements = preview / "requirements.txt"
    digest = hashlib.sha256(requirements.read_bytes()).hexdigest()
    environment = preview / ".venv"
    python = environment / "bin/python"
    environment.mkdir(exist_ok=True)
    with (environment / ".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stamp = environment / ".requirements.sha256"
        if python.is_file() and stamp.is_file() and stamp.read_text().strip() == digest:
            if probe(python, preview).returncode == 0:
                return python
        stamp.unlink(missing_ok=True)
        print(
            f"Setting up the shared cute-rs comparison environment in {environment}...",
            file=sys.stderr,
        )
        uv = shutil.which("uv")
        try:
            if not python.is_file() or not (environment / "pyvenv.cfg").is_file():
                if uv:
                    install([uv, "venv", "--allow-existing", "--python", sys.executable, str(environment)])
                else:
                    install([sys.executable, "-m", "venv", str(environment)])
            if uv:
                install([uv, "pip", "install", "--python", str(python), "-r", str(requirements)])
            else:
                pip = subprocess.run(
                    [str(python), "-m", "pip", "--version"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if pip.returncode:
                    install([str(python), "-m", "ensurepip", "--upgrade"])
                install(
                    [
                        str(python),
                        "-m",
                        "pip",
                        "install",
                        "--disable-pip-version-check",
                        "-r",
                        str(requirements),
                    ]
                )
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                "Could not set up cute-rs-preview/.venv. Enter `nix develop` (or the Dev Container), "
                "install Python's venv/ensurepip support (`python3-venv` on Debian/Ubuntu), or put "
                "`uv` on PATH; check network access and the package-manager output above, or pass "
                "a prepared interpreter via `--python` / `CUDA_OXIDE_CUTE_PYTHON`."
            ) from error
        result = probe(python, preview)
        if result.returncode:
            raise RuntimeError(
                f"Comparison dependencies installed, but import validation failed:\n{result.stderr}"
                f"Install a compatible CUDA-enabled PyTorch + CuTeDSL build in {environment}, "
                "or select a prepared interpreter via `--python` or `CUDA_OXIDE_CUTE_PYTHON`."
            )
        pending = stamp.with_suffix(".tmp")
        pending.write_text(digest + "\n")
        pending.replace(stamp)
        return python


def main() -> int:
    """Provision cute-rs-preview/.venv and print its interpreter path to stdout."""
    if sys.argv[1:] in (["--help"], ["-h"]):
        print(__doc__)
        return 0
    if sys.argv[1:]:
        print("Usage: python3 setup_venv.py", file=sys.stderr)
        return 2
    try:
        print(ensure_environment())
    except (OSError, RuntimeError) as error:
        print(f"cute-rs comparison setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
