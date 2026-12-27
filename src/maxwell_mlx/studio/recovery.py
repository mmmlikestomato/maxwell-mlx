"""One private snapshot per active editor, independent from saved projects."""

import json
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QIODevice, QLockFile, QSaveFile

from .model import validate_structure


def atomic_save(path, document):
    target = QSaveFile(str(path))
    data = json.dumps(document, indent=2, allow_nan=False).encode()
    if not target.open(QIODevice.WriteOnly):
        raise OSError(target.errorString())
    if target.write(data) != len(data):
        target.cancelWriting()
        raise OSError(target.errorString())
    if not target.commit():
        raise OSError(target.errorString())


def lock_for(path):
    lock = QLockFile(str(path) + ".lock")
    lock.setStaleLockTime(0)
    return lock


class Draft:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.path = self.directory / (uuid4().hex + ".mxsim")
        self.lock = lock_for(self.path)

    def store(self, document):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not self.lock.isLocked() and not self.lock.tryLock(0):
            raise OSError("Unable to lock recovery folder")
        atomic_save(self.path, document)

    def clear(self):
        if self.lock.isLocked():
            self.path.unlink(missing_ok=True)
            self.lock.unlock()

    def candidates(self):
        for path in sorted(self.directory.glob("*.mxsim")):
            if path == self.path or path.is_symlink():
                continue
            lock = lock_for(path)
            if not lock.tryLock(0):
                continue
            try:
                yield path
            finally:
                lock.unlock()

    @staticmethod
    def read(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        validate_structure(data)
        return data
