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

namespace MechFaber.Fem.Tests;

/// <summary>
/// One worker for the whole run, and a folder of its own with the bar's surface file in it. The tests run one after another (each solve takes every core).
/// </summary>
public sealed class EngineFixture : IAsyncLifetime
{
    public string Folder { get; } = Path.Combine(Path.GetTempPath(), "fem-net-tests-" + Guid.NewGuid().ToString("N")[..8]);

    public FemWorker Worker { get; } = new();

    public async ValueTask InitializeAsync()
    {
        Directory.CreateDirectory(Folder);
        await File.WriteAllTextAsync(Path.Combine(Folder, "bar.surface.json"), Bar.SurfaceJson());
    }

    public async ValueTask DisposeAsync()
    {
        await Worker.DisposeAsync();
        try
        {
            Directory.Delete(Folder, recursive: true);
        }
        catch (IOException)
        {
        }
    }
}

[CollectionDefinition("engine", DisableParallelization = true)]
public sealed class EngineCollection : ICollectionFixture<EngineFixture>;
