// mechfaber-fem: MechFaber's finite element engine
// Copyright (c) 2026-27 Argentron Technologies Private Limited,
// to the extent copyright applies.
// SPDX-License-Identifier: AGPL-3.0-only
//
// This file is part of mechfaber-fem, which is free software: you can redistribute it
// and/or modify it under the terms of the GNU Affero General Public License, version 3
// only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
// WARRANTY; see the file LICENSE for more details.
//
// Alternatively, this file may be used under the terms of a written commercial licence
// agreement with Argentron Technologies Private Limited. See the file NOTICE.

using System.Runtime.InteropServices;

namespace MechFaber.Fem;

/// <summary>
/// Where the engine's program, <c>mechfaber-fem</c>, is on this computer. The package carries it under
/// <c>runtimes/&lt;rid&gt;/native/</c>.
/// </summary>
public static class FemRuntime
{
    /// <summary>The worker's wire protocol these bindings speak (the <c>protocol</c> of its ready line).</summary>
    public const int ExpectedProtocol = 1;

    /// <summary>This platform's runtime identifier as the package's folders name it: win-x64, osx-arm64, linux-x64.</summary>
    public static string RuntimeIdentifier
    {
        get
        {
            var os = OperatingSystem.IsWindows() ? "win" : OperatingSystem.IsMacOS() ? "osx" : "linux";
            var arch = RuntimeInformation.ProcessArchitecture switch
            {
                Architecture.X64 => "x64",
                Architecture.Arm64 => "arm64",
                var other => other.ToString().ToLowerInvariant(),
            };
            return $"{os}-{arch}";
        }
    }

    /// <summary>The program's file name on this platform.</summary>
    public static string ProgramFileName => OperatingSystem.IsWindows() ? "mechfaber-fem.exe" : "mechfaber-fem";

    /// <summary>The engine's program: beside the application, then under <c>runtimes/&lt;rid&gt;/native/</c>.</summary>
    /// <param name="folders">Folders to look in first (a settings folder, a tools folder).</param>
    /// <returns>Its full path; null when it is not installed.</returns>
    public static string? FindProgram(params string?[] folders) => Find(ProgramFileName, folders);

    /// <summary>A file of the engine's: in the folders named, beside the application, then under <c>runtimes/&lt;rid&gt;/native/</c>.</summary>
    /// <param name="file">Its name.</param>
    /// <param name="folders">Folders to look in first.</param>
    /// <returns>Its full path; null when it is not there.</returns>
    public static string? Find(string file, params string?[] folders)
    {
        var root = AppContext.BaseDirectory;
        var candidates = new List<string>();
        candidates.AddRange(folders.Where(f => !string.IsNullOrEmpty(f))!);
        candidates.Add(root);
        candidates.Add(Path.Combine(root, "runtimes", RuntimeIdentifier, "native"));

        foreach (var folder in candidates)
        {
            var candidate = Path.Combine(folder, file);
            if (File.Exists(candidate))
            {
                return Path.GetFullPath(candidate);
            }
        }

        return null;
    }
}
