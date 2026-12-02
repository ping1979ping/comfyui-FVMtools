"""Contract tests for the tracked standard prompt catalog.

Only the standard layer is checked (``standard_root()``); personal entries
in ``custom/`` are not part of the repo and not asserted on.
"""

import json
import os

import pytest

from core.jb.catalog import DEFAULT_CATEGORIES, standard_root
from core.jb.serialize import dict_to_rows, rows_to_dict


def _standard_entries():
    root = standard_root()
    for cat in sorted(os.listdir(root)):
        sub = os.path.join(root, cat)
        if os.path.isdir(sub):
            for f in sorted(os.listdir(sub)):
                if f.endswith(".json"):
                    yield cat, os.path.join(sub, f)


def test_every_default_category_has_a_standard_example():
    cats = {cat for cat, _ in _standard_entries()}
    assert set(DEFAULT_CATEGORIES) <= cats


@pytest.mark.parametrize("category,path", list(_standard_entries()))
def test_standard_entry_parses_and_round_trips(category, path):
    with open(path, encoding="utf-8") as f:
        entry = json.load(f)
    assert isinstance(entry, dict) and entry, path
    assert rows_to_dict(dict_to_rows(entry)) == entry
