"""Independent Git hunk mutation candidates."""

import difflib
import io
import re
import tokenize
from pathlib import Path

from .discovery import load_source, match_directive_for_lines, suppressions_detailed
from .model import Edit, stable_id


def _split_lines(text: str) -> list[str]:
    return re.findall(r"[^\n]*\n|[^\n]+", text)


def reversions(root: Path, selection, previous):
    edits = []
    for path in selection.paths:
        original = previous.get(path)
        if original is None:
            continue
        source = load_source(root / path, root)
        encoding, _ = tokenize.detect_encoding(io.BytesIO(original).readline)
        old = original.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
        current = _split_lines(source.text)
        past = _split_lines(old)
        offsets = [0]
        for line in current:
            offsets.append(offsets[-1] + len(line))
        ignore_by_line, _ = suppressions_detailed(source)
        occurrences = {}
        for action, a, b, c, d in difflib.SequenceMatcher(
            None, current, past, autojunk=False
        ).get_opcodes():
            if action == "equal":
                continue
            before = "".join(current[a:b])
            after = "".join(past[c:d])
            if not before and not after:
                continue
            key = (before, after)
            occurrence = occurrences.get(key, 0)
            occurrences[key] = occurrence + 1
            if not selection.reverts(path, a + 1, max(a + 1, b)):
                continue
            last_line = max(a + 1, b)
            endpoint = len(source.lines[last_line - 1]) + 1 if before else 1
            edit_id = stable_id(path, "git-revert", before, after, str(occurrence))
            directive = match_directive_for_lines(
                ignore_by_line, a + 1, last_line, "git-revert", after, 1
            )
            reason = directive.reason if directive is not None else None
            edits.append(
                Edit(
                    edit_id,
                    path,
                    a + 1,
                    1,
                    last_line,
                    endpoint,
                    offsets[a],
                    offsets[b],
                    before,
                    after,
                    "git-revert",
                    ignore=reason,
                    is_expression=False,
                    added_only=not after,
                )
            )
    return edits
