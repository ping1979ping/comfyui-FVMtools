"""Custom layer for outfit and location lists (core/user_data.py)."""

import os

from core import location_engine, outfit_lists


def _write(path, text="x | 1.0\n"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def test_outfit_custom_set_is_listed_and_overrides(tmp_path, monkeypatch):
    std, cus = tmp_path / "std", tmp_path / "custom"
    monkeypatch.setattr(outfit_lists, "_list_roots", lambda: [str(cus), str(std)])
    _write(str(std / "a" / "fabrics.txt"))
    _write(str(std / "a" / "top.txt"), "std\n")
    _write(str(cus / "b" / "fabrics.txt"))
    _write(str(cus / "a" / "top.txt"), "mine\n")  # per-file override, no fabrics.txt
    assert outfit_lists.get_available_sets() == ["a", "b"]
    assert outfit_lists._resolve_outfit_path("a", "top.txt") == str(cus / "a" / "top.txt")
    assert outfit_lists._resolve_outfit_path("a", "fabrics.txt") == str(std / "a" / "fabrics.txt")


def test_location_custom_set_is_listed_and_overrides(tmp_path, monkeypatch):
    std, cus = tmp_path / "std", tmp_path / "custom"
    monkeypatch.setattr(location_engine, "_location_roots", lambda: [str(cus), str(std)])
    _write(str(std / "indoor" / "x" / "background.txt"), "std_bg | 1.0\n")
    _write(str(cus / "indoor" / "y" / "background.txt"), "own_bg | 1.0\n")
    _write(str(cus / "indoor" / "x" / "background.txt"), "mine_bg | 1.0\n")
    assert location_engine.get_available_location_sets() == ["indoor/x", "indoor/y"]
    names = [e["name"] for e in location_engine.load_location_elements("background", "indoor/x")]
    assert names == ["mine_bg"]


def test_custom_dir_is_never_tracked():
    """custom/ is private: only its .gitkeep may be in the repo."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = subprocess.run(["git", "ls-files", "custom"], cwd=root,
                         capture_output=True, text=True, check=True).stdout.split()
    assert out in ([], ["custom/.gitkeep"]), out
