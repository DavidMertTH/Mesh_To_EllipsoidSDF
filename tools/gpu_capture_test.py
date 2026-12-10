"""CUDA graph captures and GUI event dispatch exclude each other (gpu_capture)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

import gpu_capture  # noqa: E402

wp.init()
CUDA = wp.is_cuda_available()


@wp.kernel
def _add_one(a: wp.array(dtype=wp.float32)):
    i = wp.tid()
    a[i] = a[i] + 1.0


class CaptureLockTest(unittest.TestCase):
    def test_capture_is_skipped_while_another_thread_holds_the_lock(self):
        held, release = threading.Event(), threading.Event()

        def gui():
            with gpu_capture.CAPTURE_LOCK:
                held.set()
                release.wait(5.0)

        thread = threading.Thread(target=gui)
        thread.start()
        try:
            self.assertTrue(held.wait(5.0))
            self.assertFalse(gpu_capture.begin("cpu"))   # busy: no capture, no wait
        finally:
            release.set()
            thread.join()

    @unittest.skipUnless(CUDA, "CUDA graphs need a GPU")
    def test_captured_graph_replays_and_releases_the_lock(self):
        a = wp.zeros(8, dtype=wp.float32, device="cuda:0")
        wp.launch(_add_one, dim=8, inputs=[a], device="cuda:0")   # module loaded outside
        self.assertTrue(gpu_capture.begin("cuda:0"))
        wp.launch(_add_one, dim=8, inputs=[a], device="cuda:0")
        graph = gpu_capture.end("cuda:0")
        wp.capture_launch(graph)
        wp.capture_launch(graph)
        np.testing.assert_array_equal(a.numpy(), np.full(8, 3.0, np.float32))
        acquired = gpu_capture.CAPTURE_LOCK.acquire(blocking=False)
        self.assertTrue(acquired)                       # end() released it
        gpu_capture.CAPTURE_LOCK.release()

    def test_guarded_application_holds_the_lock_while_dispatching(self):
        from PySide6 import QtCore, QtWidgets
        app = QtWidgets.QApplication.instance()
        if app is not None and not isinstance(app, gpu_capture.GuardedApplication):
            self.skipTest("another QApplication already exists in this process")
        app = app or gpu_capture.GuardedApplication([])
        self.assertTrue(gpu_capture.gui_guarded())
        seen = []

        class Probe(QtCore.QObject):
            def event(self, event):
                if event.type() == QtCore.QEvent.Type.User:
                    result = []
                    thread = threading.Thread(
                        target=lambda: result.append(gpu_capture.CAPTURE_LOCK.acquire(blocking=False)))
                    thread.start()
                    thread.join()
                    seen.append(result[0])
                    return True
                return super().event(event)

        probe = Probe()
        QtCore.QCoreApplication.sendEvent(probe, QtCore.QEvent(QtCore.QEvent.Type.User))
        self.assertEqual(seen, [False])                 # another thread could not capture


if __name__ == "__main__":
    unittest.main()
