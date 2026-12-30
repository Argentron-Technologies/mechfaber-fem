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

// A cantilever solved with the packed package, against beam theory.
using MechFaber.Fem;
using MechFaber.Fem.Tests;

var folder = Directory.CreateTempSubdirectory("fem-package-").FullName;
await File.WriteAllTextAsync(Path.Combine(folder, "bar.surface.json"), Bar.SurfaceJson());

await using (var worker = new FemWorker())
{
    var reply = await worker.SendAsync(Bar.Cantilever(folder));
    if (!reply.Ok)
    {
        Console.WriteLine($"FAIL {reply.Error}");
        return 1;
    }

    // the tip: P L^3 / 3 E I in bending, plus P L / (k G A) in shear (k = 5/6)
    var shearModulus = Bar.EMpa / (2 * (1 + Bar.Nu));
    var tip = 100 * Math.Pow(Bar.Length, 3) / (3 * Bar.EMpa * Bar.Inertia) + 100 * Bar.Length / (5.0 / 6 * shearModulus * Bar.Area);
    var ok = Check("tip, mm", reply.Result.GetProperty("max_displacement_mm").GetDouble(), tip, 0.03)
             & Check("mass, kg", reply.Result.GetProperty("mass_kg").GetDouble(), Bar.Length * Bar.Area * Bar.DensityGCm3 * 1e-6, 0.001);
    if (!ok) return 1;
}

Directory.Delete(folder, recursive: true);
return 0;

static bool Check(string what, double got, double want, double within)
{
    var ok = Math.Abs(got - want) <= within * want;
    Console.WriteLine($"{(ok ? "ok  " : "FAIL")} {what}: {got:G6}, expected {want:G6} within {within:P1}");
    return ok;
}
