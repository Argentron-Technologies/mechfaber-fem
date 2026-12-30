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
Builds and tests mechfaber-fem for Windows, Mac and Linux from this PC, and makes the one MechFaber.Fem package of all three.
.DESCRIPTION
Windows is built here, the Mac over ssh, and Linux in WSL after Windows (they share this PC). What is built is this
folder as it is, uncommitted changes included. The other two build in ~/mechfaber-fem-build/FEM; a source file deleted here
stays there until it is deleted by hand. Nothing is packed unless all three built and passed.
.PARAMETER Suffix
The package's version is mechfaber-fem's own with this after it: 0.23.0-local.1. A package that exists is never overwritten.
.PARAMETER Feed
The folder the package goes to.
.EXAMPLE
pwsh scripts/build-all.ps1 -Suffix local.2 -Feed C:\packages
#>
param(
    [string]$Suffix = 'local.1',
    [string]$Feed = (Join-Path (Split-Path $PSScriptRoot) 'dist/packages'),
    [string]$Mac = 'mac',
    [string]$Distro = 'Ubuntu-22.04',
    [switch]$NoTest
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$root = Split-Path $PSScriptRoot
$dist = Join-Path $root 'dist'
$version = [regex]::Match((Get-Content -Raw (Join-Path $root 'engine/Cargo.toml')), '(?m)^version = "([^"]+)"').Groups[1].Value
$package = Join-Path $Feed "MechFaber.Fem.$version-$Suffix.nupkg"
if (Test-Path $package) { throw "$package exists already: give another -Suffix" }
$quick = if ($NoTest) { '--no-test' } else { '' }
$clock = [Diagnostics.Stopwatch]::StartNew()
$natives = @{ 'win-x64' = @('mechfaber-fem.exe'); 'osx-arm64' = @('mechfaber-fem'); 'linux-x64' = @('mechfaber-fem') }

Push-Location $root
try {
    # both are asked for first: better now than after the Windows build
    ssh -o BatchMode=yes -o ConnectTimeout=10 $Mac 'mkdir -p ~/mechfaber-fem-build/FEM'
    wsl -d $Distro -e bash -c 'mkdir -p ~/mechfaber-fem-build/FEM'

    Write-Host "== mechfaber-fem $version for three platforms" -ForegroundColor Cyan
    foreach ($rid in $natives.Keys) { New-Item -ItemType Directory -Force (Join-Path $dist "native/$rid") | Out-Null }
    $list = Join-Path $dist 'source.txt'
    git ls-files --cached --others --exclude-standard | Where-Object { Test-Path -LiteralPath $_ } | Set-Content $list
    # (Windows' own tar: another one in the path may read D: as a computer's name)
    & "$env:SystemRoot/System32/tar.exe" -czf dist/source.tgz -T dist/source.txt

    Write-Host "== Mac: building on $Mac meanwhile; its log is dist/mac.log" -ForegroundColor Cyan
    scp -q -o BatchMode=yes dist/source.tgz "${Mac}:mechfaber-fem-build/source.tgz"
    $onMac = Start-Process ssh -PassThru -NoNewWindow -RedirectStandardOutput dist/mac.log -RedirectStandardError dist/mac.err.log -ArgumentList @(
        '-o', 'BatchMode=yes', $Mac, "`"cd ~/mechfaber-fem-build/FEM && tar -xzf ../source.tgz && caffeinate -i bash scripts/build.sh $quick`"")
    $null = $onMac.Handle   # (without it the exit code is lost)

    & (Join-Path $PSScriptRoot 'build.ps1') -NoTest:$NoTest

    Write-Host "== Linux, in $Distro" -ForegroundColor Cyan
    $there = (wsl -d $Distro -e wslpath -a ($dist -replace '\\', '/')).Trim()
    wsl -d $Distro -e bash -c "cd ~/mechfaber-fem-build/FEM && tar -xzf '$there/source.tgz' && bash scripts/build.sh $quick --out '$there/native/linux-x64'"

    $onMac.WaitForExit()
    Get-Content dist/mac.log | Select-String '^test result|Passed!|Failed!|^== done'
    if ($onMac.ExitCode -ne 0) { Get-Content dist/mac.err.log -Tail 20; throw "the Mac build failed (exit $($onMac.ExitCode)): see dist/mac.log and dist/mac.err.log" }
    foreach ($f in $natives['osx-arm64']) { scp -q -o BatchMode=yes "${Mac}:mechfaber-fem-build/FEM/dist/native/osx-arm64/$f" "dist/native/osx-arm64/$f" }

    Write-Host '== package' -ForegroundColor Cyan
    python scripts/licenses.py dist/THIRD-PARTY-LICENSES.txt
    New-Item -ItemType Directory -Force $Feed | Out-Null
    dotnet pack Bindings/DotNet/Fem/MechFaber.Fem -c Release "-p:Version=$version-$Suffix" -o $Feed

    # it must carry what was just built, of this version
    $zip = [IO.Compression.ZipFile]::OpenRead($package)
    try {
        foreach ($rid in $natives.Keys) {
            foreach ($f in $natives[$rid]) {
                $entry = $zip.GetEntry("runtimes/$rid/native/$f") ?? $(throw "the package lacks $rid/$f")
                $stream = $entry.Open()
                try { $inside = (Get-FileHash -InputStream $stream).Hash } finally { $stream.Dispose() }
                if ($inside -ne (Get-FileHash "dist/native/$rid/$f").Hash) { throw "the package's $rid/$f is not the one built" }
            }
        }
    }
    finally { $zip.Dispose() }
    $says = @{
        'win-x64'   = & dist/native/win-x64/mechfaber-fem.exe --version
        'osx-arm64' = ssh -o BatchMode=yes $Mac '~/mechfaber-fem-build/FEM/dist/native/osx-arm64/mechfaber-fem --version'
        'linux-x64' = wsl -d $Distro -e "$there/native/linux-x64/mechfaber-fem" --version
    }
    foreach ($rid in $says.Keys) { if ("$($says[$rid])".Trim() -ne "mechfaber-fem $version") { throw "$rid says '$($says[$rid])', not $version" } }

    Write-Host "== done in $([math]::Round($clock.Elapsed.TotalMinutes, 1)) minutes: $package" -ForegroundColor Green
    Write-Host "SHA-256 $((Get-FileHash $package).Hash.ToLower())"
}
finally { Pop-Location }
