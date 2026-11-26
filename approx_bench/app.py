"""ApproxBench start-up (``python -m approx_bench [mesh]``).

Mirrors EllipSDF's ``main.py``: same appearance mode, pyqtgraph colours,
wheel guard for spin boxes and window icon, so both apps look alike.
"""

from __future__ import annotations

import argparse
import os
import sys

if sys.stdout is None:          # pythonw
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

from PySide6 import QtCore, QtGui, QtWidgets

from .paths import ensure_repo_on_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="approx_bench",
                                     description="ApproxBench — compare shape approximation methods")
    parser.add_argument("mesh", nargs="?", default=None, help="mesh file to load at start")
    parser.add_argument("--settings", default=None,
                        help="settings file (default: approx_bench/bench_settings.json)")
    args, _ = parser.parse_known_args(argv)
    return args


def _is_dark(app: QtWidgets.QApplication) -> bool:
    try:
        import theme  # EllipSDF
        return bool(theme.is_dark_mode())
    except Exception:
        return app.palette().color(QtGui.QPalette.Window).lightness() < 128


def create_app(argv: list[str] | None = None) -> QtWidgets.QApplication:
    """QApplication with EllipSDF's styling (theme, pyqtgraph colours, wheel guard)."""
    ensure_repo_on_path()
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("EllipSDF.ApproxBench")
        except Exception:
            pass
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
        sys.argv if argv is None else [sys.argv[0], *argv])
    app.setApplicationName("ApproxBench")
    try:
        import theme  # EllipSDF: saved light / dark / system mode
        theme.apply_mode()
    except Exception:
        pass

    import pyqtgraph as pg
    pg.mkQApp()
    if _is_dark(app):
        pg.setConfigOptions(foreground="d", background="k")
    else:
        pg.setConfigOptions(foreground="k", background="w")

    try:
        from widgets import WheelGuard  # EllipSDF
        if getattr(app, "_wheel_guard", None) is None:
            app._wheel_guard = WheelGuard(app)
            app.installEventFilter(app._wheel_guard)
    except Exception:
        pass
    try:
        import branding  # EllipSDF
        app.setWindowIcon(branding.make_sdf_icon())
    except Exception:
        pass
    return app


def create_window(settings_file: str | None = None):
    from .ui.main_window import MainWindow
    win = MainWindow(settings_file=settings_file)
    icon = QtWidgets.QApplication.windowIcon()
    if not icon.isNull():
        win.setWindowIcon(icon)
    return win


def show_window(win) -> None:
    if win.has_saved_geometry:
        win.show()
    else:
        win.resize(1600, 1000)
        win.showMaximized()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    app = create_app(argv)
    win = create_window(args.settings)
    show_window(win)
    if args.mesh:
        path = os.path.abspath(args.mesh)
        QtCore.QTimer.singleShot(0, lambda: win.load_mesh(path))
    return int(app.exec())
