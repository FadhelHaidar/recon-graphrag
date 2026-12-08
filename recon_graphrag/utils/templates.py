"""Single-pass placeholder substitution for prompt templates."""

from __future__ import annotations

import re

_PLACEHOLDER_RE = re.compile(r"\{\{|\}\}|\{(\w+)\}")


def format_template(template: str, **values) -> str:
    """Substitute {name} placeholders once without re-expanding substituted values."""

    def replace(match: re.Match) -> str:
        token = match.group(0)
        if token in ("{{", "}}"):
            return token[0]
        name = match.group(1)
        return str(values[name]) if name in values else token

    return _PLACEHOLDER_RE.sub(replace, template)


def has_placeholder(template: str, name: str) -> bool:
    """Return True when {name} appears unescaped in the template."""
    return any(match.group(1) == name for match in _PLACEHOLDER_RE.finditer(template))
