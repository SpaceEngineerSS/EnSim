"""Copies of unsaved work, kept so that a crash or a power cut does not lose it.

While a project has unsaved changes the window writes it to a recovery file
every few seconds. A clean exit, a save or a discard removes the file. A file
that is still there at the next start, with no running EnSim holding its lock,
belongs to a session that ended badly, and the user is offered its contents.
"""

from __future__ import annotations

import contextlib
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QLockFile

from ensim.core.project_manager import FILE_EXTENSION, ProjectManager

from .i18n import tr

_NOTE = "recovered_from"  # top-level key added to the project JSON


@dataclass
class Orphan:
    """Unsaved work left behind by a session that did not close."""

    file: Path
    original: Path | None  # project file it was opened from, if any
    written: str  # ISO time of the copy
    lock: QLockFile  # held until the copy is restored or dropped

    @property
    def name(self) -> str:
        return self.original.stem if self.original else tr("Untitled")

    def drop(self) -> None:
        with contextlib.suppress(OSError):
            self.file.unlink()
        self.lock.unlock()
        with contextlib.suppress(OSError):
            Path(self.lock.fileName()).unlink()


def _lock_for(file: Path) -> QLockFile:
    lock = QLockFile(str(file) + ".lock")
    # Never stale by age: a session may sit open for days. A lock whose
    # process has gone is still taken over.
    lock.setStaleLockTime(0)
    return lock


class Recovery:
    """The recovery file of this session."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.file = folder / f"{uuid.uuid4().hex}{FILE_EXTENSION}"
        self._lock: QLockFile | None = None
        self._written: str | None = None  # JSON of the last copy

    def write(self, project: ProjectManager) -> bool:
        """Copy the project as it is now; False if nothing changed or it failed."""
        payload = project.to_dict()
        payload[_NOTE] = {
            "path": str(project.current_path) if project.current_path else None,
            "written": datetime.now().isoformat(timespec="seconds"),
        }
        text = json.dumps(payload, indent=2)
        comparable = json.dumps({k: v for k, v in payload.items() if k != _NOTE})
        if comparable == self._written:
            return False
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            if self._lock is None:
                self._lock = _lock_for(self.file)
                self._lock.tryLock(0)
            temporary = self.file.with_suffix(".tmp")
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, self.file)
        except OSError:
            return False
        self._written = comparable
        return True

    def clear(self) -> None:
        """Remove the copy: the work is saved, discarded or the session ends."""
        self._written = None
        with contextlib.suppress(OSError):
            self.file.unlink()
        if self._lock is not None:
            self._lock.unlock()
            with contextlib.suppress(OSError):
                Path(self._lock.fileName()).unlink()
            self._lock = None

    def orphans(self) -> list[Orphan]:
        """Copies left by sessions that are no longer running, newest first."""
        found: list[Orphan] = []
        if not self.folder.is_dir():
            return found
        for file in self.folder.glob(f"*{FILE_EXTENSION}"):
            if file == self.file:
                continue
            lock = _lock_for(file)
            if not lock.tryLock(0):
                continue  # another EnSim is running with this copy
            try:
                note = json.loads(file.read_text(encoding="utf-8")).get(_NOTE) or {}
                original = Path(note["path"]) if note.get("path") else None
                written = str(note.get("written") or "")
            except (OSError, ValueError, TypeError, AttributeError):
                # Unreadable: nothing to offer
                Orphan(file, None, "", lock).drop()
                continue
            found.append(Orphan(file, original, written, lock))
        return sorted(found, key=lambda orphan: orphan.written, reverse=True)
