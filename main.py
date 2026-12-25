"""WING-OPT AI desktop application entry point.

Usage:
    python main.py                 launch the PySide6 workspace
    python main.py --version       print version information
    python main.py --self-check    run a headless startup check (no window shown)
    python main.py --project NAME  start the GUI (a new project is created on first save)
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings


def _enable_dpi() -> None:
    pass


def run_self_check() -> int:
    """Create the window offscreen and verify every workspace constructs."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    warnings.filterwarnings("ignore")
    from PySide6.QtWidgets import QApplication
    from ui import theme
    from ui.main_window import MainWindow, NAV_ITEMS
    from ui.state import AppState

    app = QApplication.instance() or QApplication(sys.argv[:1])
    theme.apply_theme(app)
    win = MainWindow(AppState())
    for key, _label, _glyph in NAV_ITEMS:
        win.go_to(key)
    win.close()
    print("WING-OPT AI self-check OK: 7 workspaces constructed and navigable.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wing-opt-ai", description="WING-OPT AI desktop studio")
    parser.add_argument("--version", action="store_true", help="print version and exit")
    parser.add_argument("--self-check", action="store_true", help="run a headless startup check and exit")
    parser.add_argument("--project", default="", help="optional project name hint (GUI)")
    args = parser.parse_args(argv)

    if args.version:
        from ui.main_window import APP_NAME, APP_VERSION
        print(f"{APP_NAME} {APP_VERSION}")
        return 0
    if args.self_check:
        return run_self_check()

    warnings.filterwarnings("ignore")
    try:
        from PySide6.QtWidgets import QApplication
    except Exception as exc:  # noqa: BLE001
        print("PySide6 is required to run WING-OPT AI:", exc, file=sys.stderr)
        print("Install dependencies with:  pip install -r requirements.txt", file=sys.stderr)
        return 1
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("WING-OPT AI")
    app.setApplicationDisplayName("WING-OPT AI")
    app.setOrganizationName("WING-OPT AI")

    from ui import theme
    from ui.main_window import MainWindow
    from ui.state import AppState

    theme.apply_theme(app)
    state = AppState()
    if args.project:
        state.project_name = args.project.strip()
    win = MainWindow(state)
    win.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
