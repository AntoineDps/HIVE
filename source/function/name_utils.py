import re
from collections import Counter


def safe_name(text: str) -> str:
    """
    File-name-safe version of a label: "." becomes "p" (decimal point,
    e.g. 0.05 -> 0p05), any other run of characters other than letters,
    digits, "_" and "-" becomes "_" (e.g. "lin | RK4 0.05 linlinlin" ->
    "lin_RK4_0p05_linlinlin"). Used for every saved file and CSV column name.
    """
    return re.sub(r"[^\w\-]+", "_", str(text).replace(".", "p")).strip("_")


def num_tag(v, decimals: int = 1) -> str:
    """Number for a name, decimal point as "p": 2.03 -> "2p0" (decimals=1),
    "2p03" (decimals=2)."""
    return f"{float(v):.{decimals}f}".replace(".", "p")


def check_unique(names, what: str = "case label"):
    """Raise if names (labels used as keys and in file names) contain
    duplicates: two cases with one name would overwrite each other."""
    dup = sorted(n for n, c in Counter(names).items() if c > 1)
    if dup:
        raise ValueError(
            f"duplicate {what}(s) {dup}: two cases would share their results and "
            "output files. Remove one, or give the cases different tags."
        )


def legacy_safe_name(text: str) -> str:
    """Name rule before 12/2026 ("." -> "_"): to find outputs saved then."""
    return re.sub(r"[^\w\-]+", "_", str(text)).strip("_")
