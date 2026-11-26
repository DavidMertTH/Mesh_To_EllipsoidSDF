"""Cancellation channel between ApproxBench and a bridge process.

The parent passes two environment variables:

* ``APPROX_BENCH_CANCEL_FILE``: a path the parent creates to request a stop;
* ``APPROX_BENCH_PARENT_PID``: the ApproxBench process, watched so a bridge
  never outlives a crashed or killed app.

``watch_parent`` polls both in a daemon thread.  On a stop request it runs
``on_cancel`` (e.g. to kill zone child processes, which Windows does not end
together with their parent) and terminates this process.

stdin is deliberately not used: on Windows a pending read on a pipe blocks
other calls on that handle (``GetFileType`` during DLL loading, for example),
which can hang imports such as torch.
"""

from __future__ import annotations

import os
import threading
import time


def _parent_alive_check():
    """Callable returning False once the ApproxBench process has exited."""
    try:
        pid = int(os.environ.get("APPROX_BENCH_PARENT_PID", "0"))
    except ValueError:
        pid = 0
    if pid <= 0:
        return lambda: True
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x00100000, False, pid)      # SYNCHRONIZE
        if not handle:
            return lambda: True
        return lambda: kernel32.WaitForSingleObject(handle, 0) != 0  # 0 = signalled (exited)

    def alive():
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    return alive


def watch_parent(on_cancel=None, interval: float = 0.2) -> None:
    cancel_file = os.environ.get("APPROX_BENCH_CANCEL_FILE")
    parent_alive = _parent_alive_check()

    def run():
        while True:
            if (cancel_file and os.path.exists(cancel_file)) or not parent_alive():
                break
            time.sleep(interval)
        try:
            if on_cancel is not None:
                on_cancel()
        finally:
            os._exit(3)

    threading.Thread(target=run, daemon=True).start()
