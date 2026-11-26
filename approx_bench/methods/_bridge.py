"""Run a bridge script in a subprocess and stream its JSON-line messages.

Methods whose code must run in its own process (EllipSDF, original MorphIt)
write their inputs to a temporary ``.npz``, start a script from
``approx_bench/bridge`` with the same interpreter, and receive messages
``@@AB {json}`` on stdout.  Other output lines are forwarded to the log.

Stopping: the parent creates the file named in ``APPROX_BENCH_CANCEL_FILE``;
the bridge (``bridge/_watch.py``) then ends its own child processes and exits.
It also exits when the process ``APPROX_BENCH_PARENT_PID`` is gone.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from ..paths import REPO_DIR
from .base import Cancelled, RunContext

PREFIX = "@@AB "


def python_executable() -> str:
    """Console interpreter next to the running one (pythonw has no stdout)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


def _stop(proc: subprocess.Popen, cancel_file: Path) -> None:
    """Ask the bridge to stop (it then ends its own child processes, which
    Windows does not kill together with it), and kill it if it does not."""
    try:
        cancel_file.touch()
        proc.wait(timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        pass
    if proc.poll() is None:
        proc.kill()


def run_bridge(script: Path, arrays: dict, job: dict, ctx: RunContext,
               on_message: Callable[[dict], None], label: str,
               python: str | None = None) -> dict:
    """Run ``script`` and return its ``result`` message.

    ``arrays`` are stored in the job file next to ``job`` (as JSON).  Every
    message except ``result`` / ``error`` is passed to ``on_message``.  Raises
    :class:`Cancelled` when the user stops the run and ``RuntimeError`` (with
    the last log lines) when the script fails.  ``python`` selects another
    interpreter (a method's own virtual environment); default: this one.
    """
    tmp = Path(tempfile.mkdtemp(prefix="approx_bench_"))
    job_path = tmp / "job.npz"
    cancel_file = tmp / "cancel"
    np.savez(job_path, job=json.dumps(job), **arrays)
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONIOENCODING="utf-8",
               PYTHONUNBUFFERED="1", APPROX_BENCH_CANCEL_FILE=str(cancel_file),
               APPROX_BENCH_PARENT_PID=str(os.getpid()))
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = subprocess.Popen(
        [python or python_executable(), "-u", str(script), str(job_path)], cwd=str(REPO_DIR), env=env,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)
    lines: queue.Queue = queue.Queue()

    def reader():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    result, error, tail = None, None, []
    try:
        while True:
            if ctx.cancelled:
                _stop(proc, cancel_file)
                raise Cancelled()
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                break
            line = line.rstrip("\n")
            if not line.startswith(PREFIX):
                if line.strip():
                    tail = (tail + [line])[-40:]
                    ctx.log(f"[{label}] {line}")
                continue
            msg = json.loads(line[len(PREFIX):])
            kind = msg.get("type")
            if kind == "result":
                result = msg
            elif kind == "error":
                error = msg.get("message", "unknown error")
            else:
                on_message(msg)
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            _stop(proc, cancel_file)
        shutil.rmtree(tmp, ignore_errors=True)
    if error or result is None:
        detail = "\n".join(tail[-8:])
        raise RuntimeError(f"{label} failed: {error or 'no result'}\n{detail}".strip())
    return result
