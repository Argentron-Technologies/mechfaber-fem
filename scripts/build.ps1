#requires -Version 7.4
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

<#
.SYNOPSIS
Builds and tests mechfaber-fem on Windows; the engine goes to dist/native/win-x64.
.EXAMPLE
pwsh scripts/build.ps1
.EXAMPLE
pwsh scripts/build.ps1 -NoTest
#>
param([switch]$NoTest)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$root = Split-Path $PSScriptRoot
$built = Join-Path $root 'artifacts/cargo/release'
$out = Join-Path $root 'dist/native/win-x64'
$solution = Join-Path $root 'Bindings/DotNet/Fem/MechFaber.Fem.slnx'

Push-Location $root
try {
    Write-Host '== build' -ForegroundColor Cyan
    cargo build --release --locked -p mechfaber-fem

    if (-not $NoTest) {
        Write-Host '== Rust tests' -ForegroundColor Cyan
        cargo test --release --locked -p mechfaber-fem -- --test-threads=4

        Write-Host '== .NET tests' -ForegroundColor Cyan
        dotnet test $solution -c Release
    }

    New-Item -ItemType Directory -Force $out | Out-Null
    Copy-Item (Join-Path $built 'mechfaber-fem.exe') $out
    Write-Host "== done: $(& (Join-Path $out 'mechfaber-fem.exe') --version) in $out" -ForegroundColor Green
}
finally { Pop-Location }
