import re


def safe_name(text: str) -> str:
    """
    File-name-safe version of a label: "." becomes "p" (decimal point,
    e.g. 0.05 -> 0p05), any other run of characters other than letters,
    digits, "_" and "-" becomes "_" (e.g. "lin | RK4 0.05 linlinlin" ->
    "lin_RK4_0p05_linlinlin"). Used for every saved file and CSV column name.
    """
    return re.sub(r"[^\w\-]+", "_", str(text).replace(".", "p")).strip("_")


def legacy_safe_name(text: str) -> str:
    """Name rule before 12/2026 ("." -> "_"): to find outputs saved then."""
    return re.sub(r"[^\w\-]+", "_", str(text)).strip("_")
