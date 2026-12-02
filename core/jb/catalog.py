"""JB catalog — directory walker for ``prompt_catalog/<category>/<name>.json``.

Catalog layout mirrors ``outfit_lists/`` and ``location_lists/``:

  prompt_catalog/
  ├── faces/
  │   └── example_face.json
  ├── garments/
  │   └── example_shirt.json
  ├── locations/
  ├── scenes/
  └── props/

Each ``.json`` file holds one snippet of structured prompt data the
JB Builder pastes as rows when picked from the Insert From Catalog
dropdown. The Edit Catalog modal calls these helpers via HTTP routes
registered in ``__init__.py``.

Two layers: the tracked standard catalog (``standard_root()``) and the
gitignored custom catalog (``catalog_root()``, see core/user_data.py).
Lookups prefer custom; writes and deletes only touch custom.
"""

from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_CATEGORIES = ("faces", "garments", "locations", "scenes", "props")


def standard_root() -> str:
    """Tracked standard catalog shipped with the repo (read-only)."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "..", "prompt_catalog"))


def catalog_root() -> str:
    """Return the writable custom catalog root.

    Auto-creates the directory + default-category subdirs on first call so
    the modal never sees a missing tree.
    """
    from ..user_data import custom_dir
    root = custom_dir("prompt_catalog")
    if not os.path.isdir(root):
        os.makedirs(root, exist_ok=True)
    for cat in DEFAULT_CATEGORIES:
        sub = os.path.join(root, cat)
        if not os.path.isdir(sub):
            os.makedirs(sub, exist_ok=True)
    return root


def list_categories() -> list[str]:
    """List visible category subdirectories under ``prompt_catalog/``."""
    cats = set()
    for root in _roots():
        if not os.path.isdir(root):
            continue
        for entry in os.listdir(root):
            full = os.path.join(root, entry)
            if os.path.isdir(full) and not entry.startswith(("_", ".")):
                cats.add(entry)
    return sorted(cats)


def list_entries(category: str) -> list[str]:
    """List snippet names (filenames without ``.json``) in a category."""
    if not _is_safe_name(category):
        return []
    out = set()
    for root in _roots():
        sub = os.path.join(root, category)
        if not os.path.isdir(sub):
            continue
        for f in os.listdir(sub):
            if f.endswith(".json") and not f.startswith(("_", ".")):
                out.add(f[:-5])
    return sorted(out)


def read_entry(category: str, name: str) -> Any:
    """Read a snippet's JSON content. Returns ``None`` if missing."""
    if not _is_safe_name(category) or not _is_safe_name(name):
        return None
    path = next((p for p in (os.path.join(r, category, f"{name}.json")
                             for r in _roots()) if os.path.isfile(p)), None)
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except (json.JSONDecodeError, ValueError):
            return None


def write_entry(category: str, name: str, data: Any) -> bool:
    """Write a snippet's JSON content. Auto-creates the category dir."""
    if not _is_safe_name(category) or not _is_safe_name(name):
        return False
    root = catalog_root()
    sub = os.path.join(root, category)
    os.makedirs(sub, exist_ok=True)
    path = os.path.join(sub, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    return True


def is_custom(category: str, name: str) -> bool:
    """True if the entry has a custom-layer file."""
    path = _entry_path(category, name)
    return path is not None and os.path.isfile(path)


def delete_entry(category: str, name: str) -> bool:
    """Delete a custom snippet file. Standard entries are never deleted."""
    path = _entry_path(category, name)
    if path is None or not os.path.isfile(path):
        return False
    os.remove(path)
    return True


# ─── helpers ───────────────────────────────────────────────────────────


def _is_safe_name(name: str) -> bool:
    """Reject path-traversal / weird characters in category and entry names."""
    if not isinstance(name, str) or not name:
        return False
    if "/" in name or "\\" in name or ".." in name:
        return False
    if name.startswith(("_", ".")):
        return False
    return True


def _roots() -> list[str]:
    return [catalog_root(), standard_root()]


def _entry_path(category: str, name: str) -> str | None:
    """Custom-layer path of an entry (the only writable location)."""
    if not _is_safe_name(category) or not _is_safe_name(name):
        return None
    root = catalog_root()
    return os.path.join(root, category, f"{name}.json")
