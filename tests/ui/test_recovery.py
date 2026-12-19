"""Recovery copies of unsaved work and their restoration after a crash."""

import json

import pytest
from PyQt6.QtWidgets import QMessageBox

from ensim.core.project_manager import ProjectManager
from ensim.ui.recovery import Recovery

pytestmark = pytest.mark.gui


def _second_window(qapp, settings_path):
    from ensim.ui.settings import Settings
    from ensim.ui.tasks import TaskRunner
    from ensim.ui.windows.main_window import MainWindow

    win = MainWindow(Settings(settings_path), TaskRunner(synchronous=True))
    win.show()
    qapp.processEvents()
    return win


def test_copy_is_written_only_for_changes_and_removed_on_save(example, tmp_path):
    win = example
    folder = win.settings.recovery_dir
    win.autosave()
    assert not folder.exists() or not list(folder.glob("*.ensim"))

    win.workspace.update("engine", chamber_pressure_bar=31.0)
    win.autosave()
    files = list(folder.glob("*.ensim"))
    assert files == [win.recovery.file]
    saved = json.loads(files[0].read_text(encoding="utf-8"))
    assert saved["engine"]["chamber_pressure_bar"] == 31.0
    assert saved["recovered_from"]["path"].endswith("kerolox_sounding_rocket.ensim")
    # Nothing new: no rewrite
    stamp = files[0].stat().st_mtime_ns
    assert not win.recovery.write(win.workspace.project)
    assert files[0].stat().st_mtime_ns == stamp

    assert win._save(tmp_path / "mine.ensim")
    assert not list(folder.glob("*"))


def test_a_running_session_is_not_mistaken_for_a_crash(example, qapp, tmp_path, monkeypatch):
    first = example
    first.workspace.update("engine", of_ratio=2.6)
    first.autosave()
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a))
    second = _second_window(qapp, tmp_path / "settings.ini")
    try:
        assert second.settings.recovery_dir == first.settings.recovery_dir
        assert not second.offer_recovery()
        assert not asked
        assert first.recovery.file.exists()
    finally:
        second.close()


def test_work_of_a_crashed_session_is_offered_and_restored(window, qapp, tmp_path, monkeypatch):
    folder = window.settings.recovery_dir
    # What a killed session leaves: its copy and its lock file, with no live owner
    crashed = ProjectManager()
    crashed.new_project()
    crashed.data.engine.chamber_pressure_bar = 77.0
    crashed.current_path = tmp_path / "flight_engine.ensim"
    dead = Recovery(folder)
    assert dead.write(crashed)
    dead._lock.unlock()
    older = Recovery(folder)
    crashed.data.engine.chamber_pressure_bar = 55.0
    older.write(crashed)
    older._lock.unlock()
    note = json.loads(older.file.read_text(encoding="utf-8"))
    note["recovered_from"]["written"] = "2020-01-01T00:00:00"
    older.file.write_text(json.dumps(note), encoding="utf-8")
    (folder / "broken.ensim").write_text("{", encoding="utf-8")

    asked = []

    def answer(_parent, _title, text, *_rest):
        asked.append(text)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", answer)
    assert window.offer_recovery()
    assert "flight_engine" in asked[0] and "1 older unsaved" in asked[0]
    project = window.workspace.project
    assert project.data.engine.chamber_pressure_bar == 77.0
    assert project.current_path == tmp_path / "flight_engine.ensim"
    assert project.is_modified and window.windowTitle().startswith("flight_engine *")
    # The old copies are gone; the restored work is protected by this session's own copy
    assert list(folder.glob("*.ensim")) == [window.recovery.file]
    assert not window.offer_recovery()


def test_declining_discards_the_copy(window, monkeypatch):
    folder = window.settings.recovery_dir
    crashed = ProjectManager()
    crashed.new_project()
    crashed.data.engine.of_ratio = 9.0
    dead = Recovery(folder)
    dead.write(crashed)
    dead._lock.unlock()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    before = window.workspace.data.engine.of_ratio
    assert not window.offer_recovery()
    assert window.workspace.data.engine.of_ratio == before
    assert not list(folder.glob("*.ensim"))


def test_closing_removes_the_copy(qapp, tmp_path):
    win = _second_window(qapp, tmp_path / "settings.ini")
    win.workspace.update("engine", of_ratio=3.3)
    win.autosave()
    assert win.recovery.file.exists()
    win.workspace.project._modified = False
    win.close()
    assert not list(win.settings.recovery_dir.glob("*"))


def test_saving_replaces_the_file_whole(tmp_path):
    manager = ProjectManager()
    manager.new_project()
    target = manager.save(tmp_path / "project")
    manager.data.engine.of_ratio = 4.4
    manager.save()
    assert json.loads(target.read_text(encoding="utf-8"))["engine"]["of_ratio"] == 4.4
    assert [p.name for p in tmp_path.iterdir()] == ["project.ensim"]
