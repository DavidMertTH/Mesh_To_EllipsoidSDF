"""Background execution: method fits and metric evaluation.

Every fit runs in a :class:`MethodWorker` (a ``QThread``); the
:class:`RunQueue` starts the queued columns strictly one after another (the
GPU code of the methods must not run concurrently).  :class:`MetricsWorker`
builds the ground truth once and evaluates the finished columns in sequence.

All worker signals are emitted from the worker thread and therefore arrive in
the GUI thread as queued calls; receivers are bound methods of GUI-thread
``QObject``s, never plain lambdas.
"""

from __future__ import annotations

import time
import traceback
from typing import Callable

from PySide6 import QtCore

from ..core.mesh import InputMesh
from ..methods.base import ApproxMethod, ApproxResult, Cancelled, RunContext

PREVIEW_INTERVAL = 0.25          # s between preview frames sent to the GUI (~4 Hz)
PROGRESS_INTERVAL = 0.05         # s between progress updates sent to the GUI
PREVIEW_SUBDIV = 2
FINAL_SUBDIV = 3


def release_thread(thread: QtCore.QThread) -> None:
    """Dispose of a worker from a slot connected to its ``finished`` signal.

    ``finished`` is emitted from the worker thread just before it exits; the
    queued slot can run while the thread is still winding down, and destroying
    the ``QThread`` then crashes.  ``wait()`` returns once it is really gone.
    """
    thread.wait()
    thread.deleteLater()


class MethodWorker(QtCore.QThread):
    """Runs ``method.run(inp, params, ctx)`` in a thread.

    Signals (emitted from the worker thread)
    -------
    progress(float, str)                 fraction 0..1 and message (throttled)
    preview(object, object, object)      ApproxResult, TriMesh, RGBA colours (tessellated
                                         here with subdiv 2, throttled to ~4 Hz)
    log(str)                             a log line of the method
    done(object, object, object)         final ApproxResult, TriMesh, colours (subdiv 3)
    failed(str)                          full traceback
    cancelled()                          the run was stopped

    Exactly one of done / failed / cancelled is emitted, then ``QThread.finished``.
    ``outcome`` is "done", "failed" or "cancelled" afterwards.
    """

    progress = QtCore.Signal(float, str)
    preview = QtCore.Signal(object, object, object)
    log = QtCore.Signal(str)
    done = QtCore.Signal(object, object, object)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(self, method: ApproxMethod, inp: InputMesh, params: dict, parent=None):
        super().__init__(parent)
        self.method = method
        self.inp = inp
        self.params = dict(params)
        self.outcome: str | None = None
        self.error: str = ""
        self.started_at = 0.0
        self.elapsed = 0.0
        self._ctx = RunContext(on_progress=self._on_progress, on_preview=self._on_preview,
                               on_log=self._on_log, preview_interval=PREVIEW_INTERVAL)
        self._last_progress = 0.0
        self._pending_progress: tuple[float, str] | None = None
        self._last_preview = 0.0
        self._pending_preview: ApproxResult | None = None

    # ── control ──────────────────────────────────────────────────────────────
    def cancel(self) -> None:
        self._ctx.cancel()

    @property
    def cancel_requested(self) -> bool:
        return self._ctx.cancelled

    # ── callbacks (worker thread) ────────────────────────────────────────────
    def _on_progress(self, frac: float, msg: str) -> None:
        now = time.perf_counter()
        self._pending_progress = (float(frac), str(msg))
        if now - self._last_progress >= PROGRESS_INTERVAL:
            self._flush_progress(now)
        self._flush_preview(now)

    def _flush_progress(self, now: float) -> None:
        if self._pending_progress is not None:
            self._last_progress = now
            frac, msg = self._pending_progress
            self._pending_progress = None
            self.progress.emit(frac, msg)

    def _on_preview(self, result: ApproxResult) -> None:
        self._pending_preview = result
        self._flush_preview(time.perf_counter())

    def _flush_preview(self, now: float) -> None:
        if self._pending_preview is None or now - self._last_preview < PREVIEW_INTERVAL:
            return
        result, self._pending_preview = self._pending_preview, None
        self._last_preview = now
        try:
            mesh, colors = result.display(subdiv=PREVIEW_SUBDIV)
        except Exception:
            self.log.emit("Preview tessellation failed:\n" + traceback.format_exc())
            return
        self.preview.emit(result, mesh, colors)

    def _on_log(self, msg: str) -> None:
        self.log.emit(str(msg))

    # ── thread body ──────────────────────────────────────────────────────────
    def run(self) -> None:
        self.started_at = time.perf_counter()
        try:
            result = self.method.run(self.inp, dict(self.params), self._ctx)
            if not isinstance(result, ApproxResult):
                raise TypeError(f"{type(self.method).__name__}.run() returned "
                                f"{type(result).__name__}, expected ApproxResult")
            self._flush_progress(time.perf_counter())
            mesh, colors = result.display(subdiv=FINAL_SUBDIV)
            self.elapsed = time.perf_counter() - self.started_at
            self.outcome = "done"
            self.done.emit(result, mesh, colors)
        except Cancelled:
            self.elapsed = time.perf_counter() - self.started_at
            self.outcome = "cancelled"
            self.cancelled.emit()
        except BaseException:  # noqa: BLE001 - everything ends in the error state
            self.elapsed = time.perf_counter() - self.started_at
            self.error = traceback.format_exc()
            # An error raised after Stop was pressed is a consequence of the
            # cancellation (e.g. a killed subprocess), not a failure.
            self.outcome = "cancelled" if self._ctx.cancelled else "failed"
            if self.outcome == "cancelled":
                self.cancelled.emit()
            else:
                self.failed.emit(self.error)


class RunQueue(QtCore.QObject):
    """Runs queued columns one after another.

    A *column* is any object with ``method_cls``, ``title()``, ``params.values()``,
    ``attach_worker(worker, params)``, ``set_queued(bool)``.

    Signals
    -------
    columnStarted(object)            column whose worker just started
    columnEnded(object, str)         column, outcome ("done" / "failed" / "cancelled")
    progress(float, str)             overall batch fraction 0..1 and a message
    busyChanged(bool)                True while anything is running or queued
    """

    columnStarted = QtCore.Signal(object)
    columnEnded = QtCore.Signal(object, str)
    progress = QtCore.Signal(float, str)
    busyChanged = QtCore.Signal(bool)

    def __init__(self, input_provider: Callable[[], InputMesh | None], parent=None):
        super().__init__(parent)
        self._input_provider = input_provider
        self._pending: list = []
        self._current = None
        self._worker: MethodWorker | None = None
        self._busy = False
        self._blocked = False
        self._batch_total = 0
        self._batch_done = 0

    # ── state ────────────────────────────────────────────────────────────────
    @property
    def current_column(self):
        return self._current

    @property
    def current_worker(self) -> MethodWorker | None:
        return self._worker

    def pending(self) -> list:
        return list(self._pending)

    def is_busy(self) -> bool:
        return self._worker is not None or bool(self._pending)

    def is_running(self) -> bool:
        return self._worker is not None

    def set_blocked(self, blocked: bool) -> None:
        """While blocked nothing new starts (used while metrics run)."""
        self._blocked = bool(blocked)
        if not self._blocked:
            self._kick()

    # ── control ──────────────────────────────────────────────────────────────
    def enqueue(self, columns) -> None:
        added = False
        for col in columns:
            if col is self._current or col in self._pending:
                continue
            self._pending.append(col)
            col.set_queued(True)
            self._batch_total += 1
            added = True
        if added:
            self._update_busy()
            self._kick()

    def cancel_column(self, col) -> None:
        if col in self._pending:
            self._pending.remove(col)
            self._batch_total = max(self._batch_done, self._batch_total - 1)
            col.set_queued(False)
            self._update_busy()
        elif col is self._current and self._worker is not None:
            self._worker.cancel()

    def stop_all(self) -> None:
        """Cancel the running column and clear the queue."""
        pending, self._pending = self._pending, []
        for col in pending:
            col.set_queued(False)
        self._batch_total = self._batch_done + (1 if self._worker is not None else 0)
        if self._worker is not None:
            self._worker.cancel()
        self._update_busy()

    def wait(self, msecs: int = 30000) -> bool:
        """Block until the running worker ended (on shutdown).  True if idle."""
        if self._worker is None:
            return True
        return bool(self._worker.wait(int(msecs)))

    # ── internals ────────────────────────────────────────────────────────────
    def _update_busy(self) -> None:
        busy = self.is_busy()
        if busy != self._busy:
            self._busy = busy
            if not busy:
                self._batch_total = self._batch_done = 0
            self.busyChanged.emit(busy)

    def _kick(self) -> None:
        if self._worker is not None or self._blocked:
            return
        while self._pending:
            col = self._pending.pop(0)
            col.set_queued(False)
            inp = self._input_provider()
            if inp is None:
                self._batch_done += 1
                continue
            params = col.params.values()
            try:
                method = col.method_cls()
            except Exception:
                col.report_error(traceback.format_exc())
                self._batch_done += 1
                continue
            worker = MethodWorker(method, inp, params)
            self._worker, self._current = worker, col
            col.attach_worker(worker, params)
            worker.progress.connect(self._on_worker_progress)
            worker.finished.connect(self._on_worker_finished)
            self.columnStarted.emit(col)
            self._emit_progress(0.0, "starting")
            worker.start()
            return
        self._update_busy()

    def _emit_progress(self, frac: float, msg: str) -> None:
        if self._current is None:
            return
        total = max(self._batch_total, 1)
        overall = (self._batch_done + max(0.0, min(1.0, frac))) / total
        prefix = f"{self._current.title()} ({self._batch_done + 1}/{total})"
        self.progress.emit(overall, f"{prefix}: {msg}" if msg else prefix)

    @QtCore.Slot(float, str)
    def _on_worker_progress(self, frac: float, msg: str) -> None:
        if self.sender() is self._worker:
            self._emit_progress(frac, msg)

    @QtCore.Slot()
    def _on_worker_finished(self) -> None:
        worker = self.sender()
        if worker is not self._worker:
            return
        col = self._current
        self._worker = self._current = None
        self._batch_done += 1
        outcome = worker.outcome or "failed"
        release_thread(worker)
        self.columnEnded.emit(col, outcome)
        self._kick()
        self._update_busy()


class MetricsWorker(QtCore.QThread):
    """Builds the ground truth (unless given) and evaluates columns in sequence.

    ``jobs`` is a list of ``(column_id, ApproxResult)``.

    Signals (emitted from the worker thread)
    -------
    progress(float, str)          overall fraction and message
    gtReady(object)               the GroundTruth that was built (for caching)
    columnStarted(str)            column_id being evaluated
    columnDone(str, object)       column_id, EvalResult
    columnFailed(str, str)        column_id, traceback
    failed(str)                   traceback (ground truth / import failed)
    cancelled()
    allDone()                     every job was processed
    """

    progress = QtCore.Signal(float, str)
    gtReady = QtCore.Signal(object)
    columnStarted = QtCore.Signal(str)
    columnDone = QtCore.Signal(str, object)
    columnFailed = QtCore.Signal(str, str)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()
    allDone = QtCore.Signal()

    def __init__(self, inp: InputMesh, settings, jobs: list[tuple[str, ApproxResult]],
                 gt=None, labels: dict[str, str] | None = None, parent=None):
        super().__init__(parent)
        self.inp = inp
        self.settings = settings
        self.jobs = list(jobs)
        self.gt = gt
        self.labels = dict(labels or {})
        self.outcome: str | None = None
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def _check_cancel(self) -> None:
        if self._cancel:
            raise Cancelled()

    def run(self) -> None:
        n = len(self.jobs)
        gt_share = 0.0 if self.gt is not None else 0.2
        try:
            from ..metrics.evaluate import GroundTruth, evaluate
            if self.gt is None:
                self.progress.emit(0.0, "Building ground truth")
                self._check_cancel()
                self.gt = GroundTruth(self.inp, self.settings)
                self.gtReady.emit(self.gt)
            for i, (cid, result) in enumerate(self.jobs):
                self._check_cancel()
                label = self.labels.get(cid, cid)
                self.progress.emit(gt_share + (1.0 - gt_share) * i / max(n, 1),
                                   f"Measuring {label} ({i + 1}/{n})")
                self.columnStarted.emit(cid)
                try:
                    ev = evaluate(self.gt, result, self.settings, check_cancel=self._check_cancel)
                except Cancelled:
                    raise
                except BaseException:  # noqa: BLE001
                    if self._cancel:
                        raise Cancelled()
                    self.columnFailed.emit(cid, traceback.format_exc())
                    continue
                self.columnDone.emit(cid, ev)
            self.progress.emit(1.0, "Measured")
            self.outcome = "done"
            self.allDone.emit()
        except Cancelled:
            self.outcome = "cancelled"
            self.cancelled.emit()
        except BaseException:  # noqa: BLE001
            self.outcome = "failed"
            self.failed.emit(traceback.format_exc())
