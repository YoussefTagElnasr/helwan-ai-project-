"""Headless-friendly GUI smoke test (skipped automatically when no display / Tkinter is available)."""
import gc
import time

import pytest

from tests.helpers import samples

tk = pytest.importorskip("tkinter")


@pytest.fixture
def app():
    # Tkinter objects must not be finalised inside a solver thread while this test drives the Tk
    # loop by hand (update()), so pause the cyclic GC for the duration of the test.
    gc.collect()
    gc.disable()
    try:
        from gui.main_window import MainWindow
        window = MainWindow()
    except tk.TclError as exc:
        gc.enable()
        pytest.skip(f"no display available: {exc}")
    yield window
    window.destroy()
    gc.enable()
    gc.collect()      # finalise Tk objects on the main thread


def _pump(app, cond, timeout=60.0):
    end = time.time() + timeout
    while time.time() < end:
        app.update()
        if cond():
            return True
        time.sleep(0.005)
    return False


def test_each_algorithm_runs_from_the_gui(app):
    app.set_puzzle(samples()[0], validate=False)            # fixed 3x3 test puzzle
    app.speed_var.set("Instant")
    for key in ("bt", "ga", "ma"):
        app.alg_var.set(key)
        app._algorithm_changed()
        app.start()
        assert _pump(app, lambda: key in app.results and app.mode is None)
        assert app.results[key].solved
    assert app.dashboard.tree.get_children()


def test_stop_ends_the_run(app):
    app.set_puzzle(samples()[3], validate=False)            # fixed 6x6 test puzzle
    app.alg_var.set("ga")
    app.param_vars["ga"]["max_generations"].set("1000000")
    app.speed_var.set("Instant")
    app.start()
    _pump(app, lambda: False, 0.5)
    app.stop()
    ok = _pump(app, lambda: app.mode is None, 10)
    assert ok, (app.mode, app.token, app.current_solver and app.current_solver._stop_flag.is_set(), app.worker.is_alive(), app.status_var.get())
    assert app.results["ga"].status in ("stopped", "solved")


def test_invalid_parameters_are_rejected(app, monkeypatch):
    from tkinter import messagebox
    shown = []
    monkeypatch.setattr(messagebox, "showerror", lambda *a, **k: shown.append(a))
    app.alg_var.set("ga")
    app._algorithm_changed()
    app.param_vars["ga"]["mutation_rate"].set("abc")
    app.start()
    assert shown and app.mode is None


def test_editor_rejects_invalid_cage_and_builds_valid_puzzle(app):
    ed = app.editor
    ed.size_var.set("3")
    ed.reset()
    ed.selection = {(0, 0), (0, 2)}                 # not connected
    ed.target_var.set("4")
    ed._add_cage()
    assert not ed.cages
    ed.selection = {(0, 0)}
    ed.target_var.set("9")                           # impossible single value for a 3x3 grid
    ed._add_cage()
    assert not ed.cages
    ed.set_puzzle(samples()[0])
    assert ed.validate()
