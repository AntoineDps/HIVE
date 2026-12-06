import logging
import os
import shutil
import stat
import time
from pathlib import Path

log = logging.getLogger(__name__)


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


def rmtree_retry(path: Path, attempts: int = 5, wait: float = 2.0) -> bool:
    """Erase a folder (read-only files included), retrying when it is locked
    (OneDrive sync). True if erased (or absent), False after the last attempt."""
    path = Path(path)
    if not path.exists():
        return True
    for attempt in range(attempts):
        try:
            rmtree_writable(path)
            log.info("Erased %s", path)
            return True
        except PermissionError as e:
            if attempt < attempts - 1:
                log.warning(
                    "Folder locked (OneDrive sync?), retrying in %gs... (%d/%d)",
                    wait,
                    attempt + 1,
                    attempts,
                )
                time.sleep(wait)
            else:
                log.error("Could not erase %s after %d attempts: %s", path, attempts, e)
                log.error("Try pausing OneDrive sync and re-running.")
    return False
