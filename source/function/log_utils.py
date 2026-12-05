"""
# -------------------------------------------------------------------------
# Name:            log_utils.py
# Description:     Logging setup shared by the run_* scripts.
#
# capytaine (2.3.1) reconfigures the root logger when it is imported
# (capytaine/__init__.py: logging.basicConfig(level="WARNING", force=True,
# handlers=[RichHandler])). It is imported indirectly when a HydroSphere
# pickle is loaded, mid-run, which removed the console and run.log handlers
# and dropped every INFO message. Importing it first, then configuring HIVE's
# logging with force=True, keeps HIVE's configuration.
# -------------------------------------------------------------------------
"""

import logging

LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"


def setup_logging(level=logging.INFO):
    """Console logging for a run_* script (call once, at script start)."""
    try:
        import capytaine  # noqa: F401  (import side effect: resets logging)
    except ImportError:
        pass
    logging.basicConfig(level=level, format=LOG_FORMAT, force=True)
