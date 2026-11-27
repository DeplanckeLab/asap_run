"""Checks on text inputs shared by preparse.v8.py and parse.v8.py: they turn two common upload mistakes into messages that
say what to do, instead of a CSV-reader error.

- A web page saved instead of the data file (a Google Drive / Dropbox share link, a repository landing page).
- A delimiter that does not match the file (the default tab on a comma-separated file).
"""
from __future__ import annotations

_HTML_STARTS = ("<!doctype html", "<html", "<head", "<body")
_DELIMITER_NAMES = {",": "comma (,)", ";": "semicolon (;)", "\t": "tab", " ": "space"}


def html_page_message(file_path: str) -> str | None:
    """Message for a file that is an HTML page rather than data, else None."""
    try:
        with open(file_path, "rb") as f:
            head = f.read(4096)
    except OSError:
        return None
    text = head.decode("utf-8", errors="replace").lstrip("﻿ \t\r\n").lower()
    if not (text.startswith(_HTML_STARTS) or ("<html" in text and ("<head" in text or "<script" in text))):
        return None
    return ("This file is a web page (HTML), not a data file. If you gave a link (e.g. Google Drive, Dropbox, or a "
            "repository page), it led to a web page instead of the file itself: use the file's direct download link, "
            "or download the file and upload it.")


def delimiter_name(delim: str) -> str:
    return _DELIMITER_NAMES.get(delim, repr(delim))


def delimiter_hint(file_path: str, delim: str, n_lines: int = 5) -> str | None:
    """When the first lines contain no `delim` but are all split by another usual delimiter, a message naming it."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            lines = []
            for line in f:
                line = line.rstrip("\r\n")
                if line.strip():
                    lines.append(line)
                if len(lines) >= n_lines:
                    break
    except OSError:
        return None
    if not lines or any(delim in line for line in lines):
        return None
    for cand in (",", ";", "\t", " "):
        if cand == delim:
            continue
        counts = [line.count(cand) for line in lines]
        data_counts = counts[1:] or counts
        # Header may hold one field less (no name above the gene column); data lines split the same way.
        if min(counts) >= 1 and max(data_counts) - min(data_counts) <= 1:
            return (f"The file is not {delimiter_name(delim)}-separated: its lines are {delimiter_name(cand)}-separated. "
                    f"Set the delimiter to {delimiter_name(cand)}.")
    return None
