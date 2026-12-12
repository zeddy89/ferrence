#!/usr/bin/env python3
"""Emit teacher-forced code and prose examples from a frozen baseline checkout."""

import json
from pathlib import Path
import sys


def examples(root):
    files = [root / "README.md", *sorted((root / "docs").glob("*.md")),
             *sorted((root / "src").glob("*.rs"))]
    for path in files:
        text = path.read_text(encoding="utf-8")
        # Split at newlines near 1/3 and 2/3 of every file. Keep the
        # prefix large enough to exercise expert prefill in every case.
        for i in (1, 2):
            split = text.index("\n", i * len(text) // 3)
            start = text.index("\n", split - 768) + 1
            end = text.index("\n", split + 384)
            assert start < split < end
            yield dict(name=f"{path.relative_to(root)}-{i}",
                       prefix=text[start:split], continuation=text[split:end])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Pass the baseline source directory (4de697f)")
    for case in examples(Path(sys.argv[1])):
        print(json.dumps(case, ensure_ascii=False))
