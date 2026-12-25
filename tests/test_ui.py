"""Offscreen UI smoke tests (PySide6, QT_QPA_PLATFORM=offscreen set in conftest)."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PAGE_KEYS = ("dashboard", "design", "aero", "ai", "opt", "cfd", "report")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from ui import theme

    theme.apply_theme(app)
    yield app


def test_theme_qss_applied(qapp):
    from ui import theme

    qss = theme.build_qss() if hasattr(theme, "build_qss") else getattr(theme, "QSS", "") or getattr(theme, "STYLESHEET", "")
    assert isinstance(qss, str) and len(qss) > 500
    # sidebar/top bar object names referenced by main_window must be styled
    assert "Sidebar" in qss or "QFrame#Sidebar" in qss


def test_app_state_aero_compute(qapp, tmp_path):
    from database.db import ProjectStore
    from ui.state import AppState

    state = AppState(ProjectStore(tmp_path / "state.sqlite3"))
    assert state.design is not None and state.flight is not None
    bundle = state.compute_aero()
    assert state.aero is bundle
    assert bundle.result.cl == pytest.approx(bundle.result.cl)
    assert 0.3 < bundle.result.cl < 0.9
    assert len(bundle.alpha_results) >= 20
    assert len(bundle.velocity_results) >= 10
    assert len(bundle.winglet_rows) == 5
    assert bundle.panel is not None
    assert bundle.summary_dict()["result"]["cl"] == pytest.approx(bundle.result.cl)


def test_main_window_constructs_and_navigates(qapp, tmp_path):
    from PySide6.QtWidgets import QLabel
    from database.db import ProjectStore
    from ui.main_window import MainWindow
    from ui.state import AppState

    state = AppState(ProjectStore(tmp_path / "ui.sqlite3"))
    win = MainWindow(state)
    try:
        win.show()
        qapp.processEvents()
        assert set(PAGE_KEYS) <= set(win.pages.keys())
        for key in PAGE_KEYS:
            win.go_to(key)
            qapp.processEvents()
            page = win.pages[key]
            assert page is not None
            # a page header label exists with non-empty title text
            title = getattr(page, "title_label", None)
            assert isinstance(title, QLabel) and title.text().strip() != ""
        # Switching back works and does not raise
        win.go_to("dashboard")
        qapp.processEvents()
        win.go_to("aero")
        qapp.processEvents()
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_project_save_and_open_roundtrip(qapp, tmp_path):
    from database.db import ProjectStore
    from ui.state import AppState

    store = ProjectStore(tmp_path / "proj.sqlite3")
    state = AppState(store)
    pid = state.new_project("Pytest Project", "roundtrip")
    assert pid and state.project_id == pid
    state.set_design(state.design.clone(span_m=2.15, name="Custom Span"))
    state.compute_aero()
    orig_cl = state.aero.result.cl
    assert state.save_project(quiet=True) is True
    assert state.dirty is False

    # Re-open a fresh state object pointing at the same database
    store_b = ProjectStore(tmp_path / "proj.sqlite3")
    state_b = AppState(store_b)
    assert state_b.open_project(pid) is True
    assert state_b.project_name == "Pytest Project"
    assert state_b.design.span_m == pytest.approx(2.15)
    assert state_b.design.name == "Custom Span"
    # aerodynamic bundle is recomputed on open because saved results existed
    assert state_b.aero is not None
    assert state_b.aero.result.cl == pytest.approx(orig_cl, rel=1e-6)
    assert state_b.dirty is False

    state_b.delete_project(pid)
    assert store_b.get_project(pid) is None


def test_worker_runs_job_and_signals_finish(qapp):
    from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer
    from ui.widgets.common import Worker

    results = []
    errors = []

    def job(progress=None):
        if progress:
            progress({"pct": 50, "msg": "halfway"})
        return {"answer": 42}

    w = Worker(job, pass_progress=True)
    w.finished_ok.connect(lambda res: results.append(res))
    w.failed.connect(lambda msg: errors.append(msg))
    loop = QEventLoop()
    w.finished.connect(loop.quit)
    QTimer.singleShot(5000, loop.quit)
    w.start()
    loop.exec()
    w.wait(3000)
    assert not errors, errors
    assert results and results[0]["answer"] == 42


def test_pages_have_expected_core_widgets(qapp, tmp_path):
    from database.db import ProjectStore
    from ui.main_window import MainWindow
    from ui.state import AppState
    from ui.widgets.interactive3d import Interactive3DView

    state = AppState(ProjectStore(tmp_path / "widgets.sqlite3"))
    win = MainWindow(state)
    try:
        win.show()
        qapp.processEvents()
        design_page = win.pages["design"]
        assert design_page.airfoil_combo.count() >= 13
        assert isinstance(design_page.view3d, Interactive3DView)

        ai_page = win.pages["ai"]
        assert ai_page.tabs.count() >= 2
        assert ai_page.model_combo.count() >= 4
        ai_labels = [ai_page.model_combo.itemText(i) for i in range(ai_page.model_combo.count())]
        assert any("Histogram" in t or "Random Forest" in t for t in ai_labels)

        cfd_page = win.pages["cfd"]
        assert cfd_page.tabs.count() >= 3

        rep_page = win.pages["report"]
        assert rep_page.out_edit.text().strip() != ""
        assert rep_page.files_table.columnCount() == 3
        assert rep_page.btn_build.isEnabled() in (True, False)
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
