"""JB serialization — JSON ↔ row-list and strict/loose-keys emitters.

Internal data flow:

    user input (textarea / row widget) ── parse_input ──► dict (Python)
    dict ── emit(format) ──► string (output)

Row-list shape (used by the P4 JS widget):

    [
      {"key": "hosiery", "value": "", "indent": 0},
      {"key": "type",    "value": "sheer black stockings ...", "indent": 1},
      {"key": "opacity", "value": "semi-sheer (20-30 denier)", "indent": 1},
    ]

A row whose value is empty AND has children at indent+1 is a branch
(object container). A row with key but no children is a leaf with that
value (string-coerced unless it parses as JSON literal).
"""

from __future__ import annotations

import json
from typing import Any, Iterable

OutputFormat = str  # "pretty_json" | "compact_json" | "loose_keys" | "natural" | "sentences"

PRETTY_JSON   = "pretty_json"
COMPACT_JSON  = "compact_json"
LOOSE_KEYS    = "loose_keys"
NATURAL       = "natural"
SENTENCES     = "sentences"   # prose with lead-ins — see core/jb/sentences.py
ALL_FORMATS   = (PRETTY_JSON, COMPACT_JSON, LOOSE_KEYS, NATURAL, SENTENCES)

# Keys that describe HOW something was generated, not WHAT is in the image.
# JSON-native models (Ideogram 4) tolerate them; Krea 2 / Qwen reads them as
# part of the description, so "natural" and "sentences" drop them.
#
# Only FVM-specific names belong here, never everyday words: a user row named
# "style", "contrast", "warmth" or "notes" is content and must survive. Numeric
# metadata needs no entry at all (bare numbers are dropped anyway).
NON_PROMPT_KEYS = frozenset({
    "set_name", "style_preset", "coverage_target", "effective_formality",
    "active_slots", "color_role", "color_resolved", "color_mood",
    "num_colors", "harmony_type", "is_override", "region_id",
    "palette_string", "raw_tokens",
})

# Everyday words that the Outfit / Location blocks use as metadata. Dropped
# only inside such a block (a dict carrying "set_name"), never elsewhere.
BLOCK_META_KEYS = frozenset({"seed", "formality", "color_tone"})


def is_meta_key(key: Any, node: dict) -> bool:
    """True if ``node[key]`` is generation metadata, not image content."""
    ks = str(key)
    return (ks.startswith("_") or ks in NON_PROMPT_KEYS
            or (ks in BLOCK_META_KEYS and "set_name" in node))

# When a node already produced a ready-to-read phrase, use only that and skip
# the pieces it was assembled from.
PHRASE_KEYS = ("prompt_fragment", "phrase", "sentence", "text_fragment")


# ─── Parsing user input ────────────────────────────────────────────────


def parse_input(text: str) -> Any:
    """Coerce a textarea / widget string into a Python value.

    Tries strict JSON first; if that fails, tries the loose-keys form
    (auto-quoting unquoted keys); if that fails, returns the raw string.
    """
    if not isinstance(text, str):
        return text
    s = text.strip()
    if not s:
        return {}
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        pass
    # Try loose-keys: quote bareword keys before colons / commas.
    strict = _loose_to_strict(s)
    try:
        return json.loads(strict)
    except (json.JSONDecodeError, TypeError):
        pass
    # Loose-keys form may be missing the outer braces (`a: 1, b: 2`)
    # — wrap and retry.
    if not strict.lstrip().startswith(("{", "[")):
        try:
            return json.loads("{" + strict + "}")
        except (json.JSONDecodeError, TypeError):
            pass
    return s


def _loose_to_strict(text: str) -> str:
    """Convert a loose-keys string back into strict JSON.

    Handles `key: value` → `"key": value`. Walks the string char-by-char
    so we don't quote things inside string literals.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    string_quote = ""
    while i < n:
        ch = text[i]
        # Toggle string-literal mode on unescaped quote.
        if ch in ('"', "'"):
            if not in_string:
                in_string = True
                string_quote = ch
            elif ch == string_quote and (i == 0 or text[i - 1] != "\\"):
                in_string = False
            out.append(ch)
            i += 1
            continue
        if in_string:
            out.append(ch)
            i += 1
            continue
        # Look for a bareword followed by ":" (a key).
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] in "_-"):
                j += 1
            # Skip whitespace, then check if next non-space is ":"
            k = j
            while k < n and text[k] in " \t":
                k += 1
            if k < n and text[k] == ":":
                bareword = text[i:j]
                # Don't quote JSON literals
                if bareword in ("true", "false", "null"):
                    out.append(bareword)
                else:
                    out.append(f'"{bareword}"')
                i = j
                continue
        out.append(ch)
        i += 1
    return "".join(out)


# ─── Rows ↔ dict ───────────────────────────────────────────────────────


def _strip_disabled(rows: list[dict]) -> list[dict]:
    """Drop rows the user switched off, plus their whole indented subtree.

    A row with ``enabled is False`` is excluded together with every
    following row at a deeper indent (its descendants). Children keep
    their own ``enabled`` flag in the saved state, so re-enabling a
    parent restores them — but while the parent is off the entire
    subtree is omitted from the output.
    """
    out: list[dict] = []
    skip_above: int | None = None  # skip rows with indent > this threshold
    for row in rows:
        indent = int(row.get("indent", 0) or 0)
        if skip_above is not None:
            if indent > skip_above:
                continue  # still inside the disabled subtree
            skip_above = None  # left it — fall through and re-check this row
        if row.get("enabled") is False:
            skip_above = indent
            continue
        out.append(row)
    return out


def rows_to_dict(rows: Iterable[dict]) -> dict:
    """Convert a row-list with indent levels into a nested dict.

    Algorithm: maintain a stack of dicts indexed by indent level. Each
    new row attaches as a child of the most recent row at indent-1.

    A row with empty value AND a following row at higher indent → branch.
    A row with empty value and no children → empty string leaf.
    A row with non-empty value → leaf (JSON-parsed if it parses, else string).

    Rows switched off via ``enabled: false`` (and their subtree) are
    dropped before conversion.
    """
    rows = _strip_disabled(list(rows))
    if not rows:
        return {}

    root: dict = {}
    # Stack of (indent_level, dict_at_that_level) entries.
    stack: list[tuple[int, dict]] = [(-1, root)]

    for idx, row in enumerate(rows):
        key = (row.get("key") or "").strip()
        value_raw = row.get("value", "")
        indent = int(row.get("indent", 0) or 0)
        if not key:
            continue

        # Pop stack until we're at the right parent indent.
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if not stack:
            stack = [(-1, root)]
        parent = stack[-1][1]

        # Peek at the next row to decide branch vs leaf.
        next_row = rows[idx + 1] if idx + 1 < len(rows) else None
        next_indent = int((next_row or {}).get("indent", -1))
        is_branch = (
            (value_raw is None or value_raw == "")
            and next_row is not None
            and next_indent > indent
        )

        if is_branch:
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _coerce_leaf(value_raw)

    return root


def _coerce_leaf(value_raw: Any) -> Any:
    """Convert a raw row value into a Python leaf.

    - None / empty string → empty string.
    - Pure JSON literal (number / bool / null / array / object) → parsed.
    - Otherwise → string.
    """
    if value_raw is None:
        return ""
    if not isinstance(value_raw, str):
        return value_raw
    s = value_raw.strip()
    if not s:
        return ""
    if s in ("true", "false", "null"):
        return json.loads(s)
    # Try numeric / structural literals only — DON'T parse a bare quoted word
    # like '"hello"' as JSON, since the user clearly typed the quotes literally.
    if s[0] in "-0123456789[{":
        try:
            return json.loads(s)
        except (json.JSONDecodeError, TypeError):
            pass
    return value_raw


def dict_to_rows(obj: Any, indent: int = 0, key: str | None = None) -> list[dict]:
    """Inverse of rows_to_dict — flatten a nested dict for the editor.

    Used when the user picks a catalog snippet: we paste its rows into
    the Builder's row state.
    """
    out: list[dict] = []
    if key is not None:
        if isinstance(obj, dict):
            out.append({"key": key, "value": "", "indent": indent})
            for k, v in obj.items():
                out.extend(dict_to_rows(v, indent + 1, k))
            return out
        # Leaf: emit a single row with the value.
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            out.append({"key": key, "value": _leaf_repr(obj), "indent": indent})
        else:
            # Array or other — store as JSON-encoded string in the value cell.
            out.append({"key": key, "value": json.dumps(obj), "indent": indent})
        return out

    # Top-level: walk dict items
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(dict_to_rows(v, indent, k))
    return out


def _leaf_repr(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


# ─── Emission ──────────────────────────────────────────────────────────


def emit(obj: Any, fmt: OutputFormat = PRETTY_JSON) -> str:
    """Emit a Python value as a string in the requested format."""
    if fmt == COMPACT_JSON:
        return emit_strict_json(obj, indent=None)
    if fmt == LOOSE_KEYS:
        return emit_loose_keys(obj)
    if fmt == NATURAL:
        return emit_natural(obj)
    if fmt == SENTENCES:
        from .sentences import emit_sentences  # local: sentences imports this module
        return emit_sentences(obj)
    return emit_strict_json(obj, indent=2)


def natural_phrases(obj: Any) -> list[str]:
    """Collect the describing phrases from a nested structure, in order.

    Keys are dropped, generation metadata is dropped, and where a node already
    produced a finished phrase only that phrase is kept. Duplicates are removed
    because the same colour or fabric often appears in several branches.
    """
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key in PHRASE_KEYS:
                value = node.get(key)
                if isinstance(value, str) and value.strip():
                    out.append(value.strip())
                    return
            for key, value in node.items():
                # Contract for producers: a key starting with "_" marks
                # private / generation metadata and is dropped together with
                # its ENTIRE subtree — describing content must never be parked
                # under such a key. FVM_JB_Stitcher used to store bare prose
                # fragments under "__inputN" and they disappeared here without
                # a warning; it now uses the plain slot name ("input_3").
                if is_meta_key(key, node):
                    continue
                walk(value)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)
        elif isinstance(node, str):
            if node.strip():
                out.append(node.strip())
        elif isinstance(node, bool) or node is None:
            return
        elif isinstance(node, (int, float)):
            # Bare numbers never describe an image on their own.
            return

    walk(obj)

    seen: set[str] = set()
    unique: list[str] = []
    for phrase in out:
        key = phrase.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(phrase)
    return unique


def emit_natural(obj: Any, separator: str = ", ", prefix: str = "") -> str:
    """Plain prose for models that read prompts as language, not as JSON.

    Krea 2 (Qwen3-VL text encoder) has no notion of JSON keys — braces, key
    names and metadata all become part of the description. This format emits
    only the describing phrases.
    """
    phrases = natural_phrases(obj)
    if not phrases:
        return ""
    return f"{prefix}{separator.join(phrases)}"


def emit_strict_json(obj: Any, indent: int | None = 2) -> str:
    return json.dumps(obj, indent=indent, ensure_ascii=False, default=str)


def emit_ideogram(obj: Any, _level: int = 0) -> str:
    """Ideogram-4-faithful JSON: 4-space indent, scalar arrays kept inline.

    Matches the formatting that KJNodes' Ideogram 4 Prompt Builder emits
    (so ``bbox``/``color_palette`` arrays stay on one line while objects
    nest), keeping our assembler/jitter output visually consistent with
    the node it interoperates with. Key order is preserved.
    """
    pad, end = "    " * (_level + 1), "    " * _level
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, list):
        if not obj:
            return "[]"
        if all(not isinstance(x, (dict, list)) for x in obj):
            return "[" + ", ".join(emit_ideogram(x, _level) for x in obj) + "]"
        return ("[\n" + ",\n".join(pad + emit_ideogram(x, _level + 1) for x in obj)
                + "\n" + end + "]")
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [pad + json.dumps(k, ensure_ascii=False) + ": "
                 + emit_ideogram(v, _level + 1) for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + end + "}"
    return json.dumps(obj, ensure_ascii=False, default=str)


def emit_loose_keys(obj: Any, level: int = 0, _indent: int = 2) -> str:
    """Loose-keys output for SD/CLIP encoders.

    Object / array structure is still emitted with ``{}`` / ``[]`` /
    commas, but keys are written without surrounding ``"`` and string
    values are emitted **verbatim** — any ``"`` characters in the
    user's content are preserved (they're treated as content, not as
    JSON syntax). Only the structural JSON quotes that would wrap keys
    and values are dropped.

    Note: this format is NOT designed to round-trip back through
    ``parse_input`` — it's a one-way emit for encoder consumption.
    """
    pad = " " * (level * _indent)
    inner_pad = " " * ((level + 1) * _indent)

    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, (int, float)):
        return json.dumps(obj)
    if isinstance(obj, str):
        return obj

    if isinstance(obj, list):
        if not obj:
            return "[]"
        items = [emit_loose_keys(v, level + 1, _indent) for v in obj]
        return "[\n" + inner_pad + (",\n" + inner_pad).join(items) + "\n" + pad + "]"

    if isinstance(obj, dict):
        if not obj:
            return "{}"
        lines = []
        for k, v in obj.items():
            key_part = _bare_key(str(k))
            val_part = emit_loose_keys(v, level + 1, _indent)
            lines.append(f"{key_part}: {val_part}")
        return "{\n" + inner_pad + (",\n" + inner_pad).join(lines) + "\n" + pad + "}"

    # Fallback for other types
    return json.dumps(obj, default=str, ensure_ascii=False)


def _bare_key(key: str) -> str:
    """Emit a key bare — never wrapped in surrounding ``"``.

    The key text is passed through verbatim. Spaces, slashes, hyphens
    and embedded ``"`` characters all survive: a key like
    ``jerrigibb woman`` emits as ``jerrigibb woman``, and a key like
    ``weird "label"`` emits as ``weird "label"``. The format isn't
    round-trippable, so we don't try to make it parseable as strict
    JSON — consistency with what the user typed wins.
    """
    return key
