#!/usr/bin/env python3
"""Set or verify the Ferrence release version in both Cargo projects."""

import argparse
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
FILES = ("Cargo.toml", "Cargo.lock", "tp2/Cargo.toml", "tp2/Cargo.lock")
TABLE = re.compile(r"^[ \t]*(\[\[?[^\]\r\n]+\]\]?)[ \t]*(?:#.*)?\r?$", re.M)
NAME = re.compile(r"""^[ \t]*name[ \t]*=[ \t]*["']ferrence["'][ \t]*(?:#.*)?\r?$""", re.M)
VERSION = re.compile(r"""^[ \t]*version[ \t]*=[ \t]*(["'])([^"'\r\n]*)\1[ \t]*(?:#.*)?\r?$""", re.M)


def version_key(value):
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", value):
        raise ValueError(f"Expected a release version like 0.2.1, got {value!r}")
    return tuple(map(int, value.split(".")))


def package_version(path, text):
    # Restrict edits to the package table so dependencies and formatting survive.
    header = "[package]" if path.suffix == ".toml" else "[[package]]"
    tables = list(TABLE.finditer(text))
    matches = []
    for i, table in enumerate(tables):
        if table[1] != header:
            continue
        end = tables[i + 1].start() if i + 1 < len(tables) else len(text)
        if NAME.search(text, table.end(), end):
            versions = list(VERSION.finditer(text, table.end(), end))
            if len(versions) != 1:
                raise ValueError(f"Expected one ferrence version in {path}")
            matches.append(versions[0])
    if len(matches) != 1:
        raise ValueError(f"Expected one ferrence package in {path}")
    return matches[0]


def prepare(version, check):
    target = version_key(version)
    current = {}
    updates = {}
    for name in FILES:
        path = ROOT / name
        text = path.read_bytes().decode("utf-8")
        match = package_version(path, text)
        current[name] = match[2]
        updates[path] = text[:match.start(2)] + version + text[match.end(2):]

    # Validate all four files before writing any of them.
    if len(set(current.values())) != 1:
        raise ValueError("Ferrence versions disagree in " + ", ".join(
            f"{name} ({value})" for name, value in current.items()))
    old = current[FILES[0]]
    if old == version:
        print(f"Both Cargo projects match Ferrence {version}")
        return
    if check:
        raise ValueError(f"Expected Ferrence {version}, found {old}")
    if target < version_key(old):
        raise ValueError(f"Refusing to downgrade Ferrence from {old} to {version}")
    for path, text in updates.items():
        path.write_bytes(text.encode("utf-8"))
    print(f"Updated both Cargo projects from {old} to {version}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", metavar="MAJOR.MINOR.PATCH")
    parser.add_argument("--check", action="store_true", help="verify versions without editing files")
    args = parser.parse_args()
    try:
        prepare(args.version, args.check)
    except (ValueError, OSError) as error:
        parser.error(str(error))
