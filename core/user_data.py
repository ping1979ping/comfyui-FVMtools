"""Standard vs. custom data layers.

The standard sets ship with the repo (``outfit_lists/``, ``location_lists/``,
``prompt_catalog/``). Personal additions and edits live in a gitignored
custom root that mirrors that layout (``custom/outfit_lists/`` ...), so
``git pull`` never touches them and they never end up on GitHub.

Lookups check the custom layer first, then the standard one; saves always
go to the custom layer. The custom root defaults to ``<FVMtools>/custom``
and can be moved with ``[paths] custom_root`` in ``outfit_config.ini``.
"""

import os

from .config import _get_project_root, get_config


def custom_root() -> str:
    """Absolute path of the custom root (it need not exist yet)."""
    project = _get_project_root()
    path = get_config().get("paths", "custom_root", fallback="").strip()
    if not path:
        return os.path.join(project, "custom")
    return path if os.path.isabs(path) else os.path.join(project, path)


def custom_dir(kind: str) -> str:
    """Custom-layer directory for one data kind, e.g. ``outfit_lists``."""
    return os.path.join(custom_root(), kind)
