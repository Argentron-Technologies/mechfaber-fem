#!/bin/bash
# mechfaber-fem: MechFaber's finite element engine
# Copyright (c) 2026-27 Argentron Technologies Private Limited,
# to the extent copyright applies.
# SPDX-License-Identifier: AGPL-3.0-only
#
# This file is part of mechfaber-fem, which is free software: you can redistribute it
# and/or modify it under the terms of the GNU Affero General Public License, version 3
# only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
# WARRANTY; see the file LICENSE for more details.
#
# Alternatively, this file may be used under the terms of a written commercial licence
# agreement with Argentron Technologies Private Limited. See the file NOTICE.

# Builds and tests mechfaber-fem on a Mac (Apple silicon) or Linux (x64); the engine goes to
# dist/native/osx-arm64 or dist/native/linux-x64.
#
#   bash scripts/build.sh [--no-test] [--out <folder>]
#
# A Linux build runs on systems with the same glibc or a later one: build on Ubuntu 22.04 (glibc 2.35).
set -euo pipefail
cd "$(dirname "$0")/.."

test=1 out=
while [ $# -gt 0 ]; do
    case $1 in
        --no-test) test=0 ;;
        --out) [ $# -gt 1 ] || { echo "--out needs a folder" >&2; exit 2; }; out=$2; shift ;;
        *) echo "unknown option $1; see the top of $0" >&2; exit 2 ;;
    esac
    shift
done

case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) rid=osx-arm64 ;;
    Linux-x86_64) rid=linux-x64 ;;
    *) echo "mechfaber-fem is built for Apple silicon Macs and x64 Linux, not $(uname -s) $(uname -m)" >&2; exit 1 ;;
esac
out=${out:-dist/native/$rid}

# (a shell started over ssh or by WSL may not have these in its path)
if [ -d "$HOME/.dotnet" ]; then export DOTNET_ROOT="$HOME/.dotnet"; fi
export PATH="$HOME/.cargo/bin:$HOME/.dotnet:$PATH:/opt/homebrew/bin:/usr/local/share/dotnet"

if [ $rid = linux-x64 ]; then
    glibc=$(getconf GNU_LIBC_VERSION | cut -d' ' -f2)
    if [ "$(printf '%s\n2.35\n' "$glibc" | sort -V | tail -1)" != 2.35 ]; then
        echo "WARNING: glibc here is $glibc: this build will not run on Ubuntu 22.04 (2.35)" >&2
    fi
fi

echo "== build"
cargo build --release --locked -p mechfaber-fem

if [ $test = 1 ]; then
    echo "== Rust tests"
    cargo test --release --locked -p mechfaber-fem -- --test-threads=4

    echo "== .NET tests"
    dotnet test Bindings/DotNet/Fem/MechFaber.Fem.slnx -c Release
fi

mkdir -p "$out"
cp artifacts/cargo/release/mechfaber-fem "$out/"
# (a Mac's binaries are left whole: stripping one breaks its signature)
if [ $rid = linux-x64 ]; then strip "$out/mechfaber-fem"; fi
echo "== done: $(artifacts/cargo/release/mechfaber-fem --version) in $out"
