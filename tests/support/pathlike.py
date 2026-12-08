"""Path test double shared by tests of APIs accepting ``str | os.PathLike``."""

import os


class FsPath:
    """An ``os.PathLike`` that is not a ``pathlib.Path``."""

    def __init__(self, path):
        self._path = path

    def __fspath__(self):
        return os.fspath(self._path)
