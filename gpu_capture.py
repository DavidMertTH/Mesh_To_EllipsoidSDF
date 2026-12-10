"""One process-wide lock around CUDA graph captures.

Warp keeps one current stream per device for all threads.  A kernel, copy or
allocation that the GUI thread issues while the optimizer thread records a
graph would land in that graph, and a synchronization would fail.  Captures
therefore run under ``CAPTURE_LOCK``, and the application's event dispatch
holds the same lock (:class:`GuardedApplication`): no GUI code runs during a
capture, which takes milliseconds.  A capture that does not get the lock at
once is skipped (that step runs eagerly, as without graphs) and retried on a
later step, so a GUI handler that waits for the optimizer cannot deadlock.
"""

from __future__ import annotations

import threading

from PySide6 import QtWidgets

CAPTURE_LOCK = threading.RLock()
_gui_guarded = False


def gui_guarded() -> bool:
    """True once a :class:`GuardedApplication` dispatches this process's events."""
    return _gui_guarded


def begin(device) -> bool:
    """Start a capture on *device*'s current stream if the lock is free (True: capturing)."""
    if not CAPTURE_LOCK.acquire(blocking=False):
        return False
    try:
        import warp as wp
        wp.capture_begin(device, force_module_load=False)
    except BaseException:
        CAPTURE_LOCK.release()
        raise
    return True


def end(device):
    """End the capture started by :func:`begin` and return its graph."""
    try:
        import warp as wp
        return wp.capture_end(device)
    finally:
        CAPTURE_LOCK.release()


class GuardedApplication(QtWidgets.QApplication):
    """``QApplication`` whose event dispatch waits while a graph is being captured."""

    def __init__(self, *args):
        super().__init__(*args)
        global _gui_guarded
        _gui_guarded = True

    def notify(self, receiver, event):
        with CAPTURE_LOCK:
            return super().notify(receiver, event)
