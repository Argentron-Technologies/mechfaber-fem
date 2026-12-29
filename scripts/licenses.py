# mechfaber-femx: MechFaber's finite element engine
# Copyright (c) 2026-27 Argentron Technologies Private Limited,
# to the extent copyright applies.
# SPDX-License-Identifier: AGPL-3.0-only
#
# This file is part of mechfaber-femx, which is free software: you can redistribute it
# and/or modify it under the terms of the GNU Affero General Public License, version 3
# only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
# WARRANTY; see the file LICENSE for more details.
#
# Alternatively, this file may be used under the terms of a written commercial licence
# agreement with Argentron Technologies Private Limited. See the file NOTICE.
"""Writes the licence texts of every Rust library a program is built from, for the package that carries it.

    python scripts/licenses.py <out file> [<Cargo.toml> <package>]

Each text comes from the library's own source, as cargo downloaded it. A library that ships no text is listed
with its licence, authors and address; the standard text of that licence stands once at the end.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["x86_64-pc-windows-msvc", "aarch64-apple-darwin", "x86_64-unknown-linux-gnu"]
NAMES = ("licen", "copying", "notice", "unlicense", "copyright")


def built_from(manifest, package):
    """The libraries of other people the package's program is built from, on any platform; build and test tools are not in it."""
    found = {}
    for target in TARGETS:
        said = subprocess.run(["cargo", "metadata", "--offline", "--locked", "--format-version", "1", "--filter-platform", target,
                               "--manifest-path", str(manifest)], capture_output=True, check=True)
        meta = json.loads(said.stdout)
        packages = {p["id"]: p for p in meta["packages"]}
        nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
        todo, seen = [next(i for i, p in packages.items() if p["name"] == package)], set()
        while todo:
            one = todo.pop()
            if one in seen:
                continue
            seen.add(one)
            if packages[one]["source"]:
                found[one] = packages[one]
            todo += [d["pkg"] for d in nodes[one]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
    return sorted(found.values(), key=lambda p: (p["name"], p["version"]))


def main():
    out = Path(sys.argv[1])
    manifest, package = (Path(sys.argv[2]), sys.argv[3]) if len(sys.argv) > 3 else (ROOT / "Cargo.toml", "mechfaber-femx")
    texts, without = {}, []
    for p in built_from(manifest, package):
        files = [f for f in sorted(Path(p["manifest_path"]).parent.iterdir()) if f.is_file() and f.name.lower().startswith(NAMES)]
        if not files:
            without.append(p)
        for f in files:
            text = f.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip()
            texts.setdefault(text, []).append(f"{p['name']} {p['version']} ({p['license']})")
    if not texts:
        raise SystemExit("no licence text was found: run cargo fetch first")

    line = "=" * 100
    parts = [f"The Rust libraries {package} is built from, and their licences."]
    if without:
        parts.append(line + "\nThese ship no licence text of their own:\n\n" + "\n".join(
            f"{p['name']} {p['version']}: {p['license']}; {', '.join(p['authors']) or 'its authors'}; {p['repository'] or ''}" for p in without)
            + "\n\nMIT: the text at the end. Apache-2.0: https://www.apache.org/licenses/LICENSE-2.0, whose text stands below with other libraries.")
    parts += [f"{line}\n{chr(10).join(sorted(set(who)))}\n{line}\n\n{text}" for text, who in sorted(texts.items(), key=lambda t: sorted(t[1]))]
    parts.append(line + "\nThe MIT License\n" + line + "\n\n" + MIT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    print(f"{out}: {sum(len(set(w)) for w in texts.values())} notices, {len(texts)} different texts, {len(without)} libraries without one")


MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""

if __name__ == "__main__":
    main()
