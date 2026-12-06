import os
import shutil
import stat
from pathlib import Path


def _clear_readonly(func, path, exc):
    """shutil.rmtree error handler: clear the read-only flag and retry once.
    OneDrive marks synced folders read-only, which Windows refuses to delete."""
    if not isinstance(exc, PermissionError):
        raise exc
    os.chmod(path, stat.S_IWRITE)
    func(path)


def rmtree_writable(path: Path):
    """shutil.rmtree that also removes read-only files and folders (OneDrive)."""
    shutil.rmtree(path, onexc=_clear_readonly)
