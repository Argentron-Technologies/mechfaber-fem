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

/// <summary>The engine against beam theory, through the package.</summary>
[Collection("engine")]
public sealed class AnalyticTests(EngineFixture engine)
{
    [Fact]
    public async Task ACantileverDeflectsAndRingsAsBeamTheorySays()
    {
        var reply = await engine.Worker.SendAsync(Bar.Cantilever(engine.Folder), TestContext.Current.CancellationToken);
        Assert.True(reply.Ok, reply.Error);

        // the tip: P L^3 / 3 E I in bending, plus P L / (k G A) in shear (k = 5/6)
        var shearModulus = Bar.EMpa / (2 * (1 + Bar.Nu));
        var tip = 100 * Math.Pow(Bar.Length, 3) / (3 * Bar.EMpa * Bar.Inertia) + 100 * Bar.Length / (5.0 / 6 * shearModulus * Bar.Area);
        var measured = reply.Result.GetProperty("max_displacement_mm").GetDouble();
        Assert.InRange(measured, 0.97 * tip, 1.03 * tip);

        // the first cantilever mode: (1.875^2 / 2 pi) sqrt(E I / (rho A L^4)), about 836 Hz; the real bar a little under
        var slender = 1.8751 * 1.8751 / (2 * Math.PI) * Math.Sqrt(Bar.EMpa * 1e6 * Bar.Inertia * 1e-12 / (Bar.DensityGCm3 * 1e3 * Bar.Area * 1e-6 * Math.Pow(Bar.Length * 1e-3, 4)));
        var first = reply.Result.GetProperty("frequencies_hz")[0].GetDouble();
        Assert.InRange(first, 0.96 * slender, 1.01 * slender);
        Assert.Equal(Bar.Length * Bar.Area * Bar.DensityGCm3 * 1e-6, reply.Result.GetProperty("mass_kg").GetDouble(), 3);
    }
}
