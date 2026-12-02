"""Atomic text replacement; original destination survives staging failures."""

import os
from pathlib import Path
import tempfile


def atomic_write(path, text, *, overwrite=False):
    path = Path(path)
    if not overwrite and path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            # Exclusive publication: never overwrite a concurrently created file.
            os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
