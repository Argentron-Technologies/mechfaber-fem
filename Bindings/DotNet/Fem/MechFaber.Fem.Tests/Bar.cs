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

using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;

namespace MechFaber.Fem.Tests;

/// <summary>
/// The test part: a steel bar, 100 x 10 x 10 mm along x. Its answers are
/// in every textbook, so the engine is checked against them and not against itself.
/// </summary>
public static class Bar
{
    public const double Length = 100;
    public const double Side = 10;
    public const double Area = Side * Side;

    /// <summary>The second moment of area of the square section (mm^4).</summary>
    public const double Inertia = Side * Side * Side * Side / 12;

    public const double EMpa = 210000;
    public const double Nu = 0.3;
    public const double DensityGCm3 = 7.85;
    public const double YieldMpa = 250;

    /// <summary>The element size the tests mesh at (mm).</summary>
    public const double SizeMm = 2.5;

    /// <summary>The bar as an FEA surface file: its eight corners, two triangles a face, each face a plane.</summary>
    public static string SurfaceJson()
    {
        var inv = CultureInfo.InvariantCulture;
        var sb = new StringBuilder();
        sb.Append("{\"format\":\"mechfaber-fea-surface\",\"version\":1,\"units\":\"mm\",\"positions\":[");
        for (var v = 0; v < 8; v++)
        {
            var (x, y, z) = ((v & 1) * Length, ((v >> 1) & 1) * Side, ((v >> 2) & 1) * Side);
            sb.Append(v == 0 ? "" : ",").Append(inv, $"[{x},{y},{z}]");
        }

        // counter-clockwise seen from outside, two a face, in the faces' order below
        sb.Append("],\"triangles\":[[0,4,6],[0,6,2],[1,3,7],[1,7,5],[0,1,5],[0,5,4],[2,7,3],[2,6,7],[0,3,1],[0,2,3],[4,5,7],[4,7,6]],");
        sb.Append("\"tri_face\":[0,0,1,1,2,2,3,3,4,4,5,5],\"weld_distance\":2e-6,\"faces\":[");
        sb.Append("{\"surface\":\"plane\",\"normal\":[-1,0,0],\"point\":[0,0,0]},");
        sb.Append(inv, $"{{\"surface\":\"plane\",\"normal\":[1,0,0],\"point\":[{Length},0,0]}},");
        sb.Append("{\"surface\":\"plane\",\"normal\":[0,-1,0],\"point\":[0,0,0]},");
        sb.Append(inv, $"{{\"surface\":\"plane\",\"normal\":[0,1,0],\"point\":[0,{Side},0]}},");
        sb.Append("{\"surface\":\"plane\",\"normal\":[0,0,-1],\"point\":[0,0,0]},");
        sb.Append(inv, $"{{\"surface\":\"plane\",\"normal\":[0,0,1],\"point\":[0,0,{Side}]}}],");
        sb.Append(inv, $"\"volume_mm3\":{Length * Area}}}");
        return sb.ToString();
    }

    /// <summary>The bar clamped at x = 0 with 100 N down on its end face, and its first two frequencies.</summary>
    public static JsonObject Cantilever(string folder, double sizeMm = SizeMm) => new()
    {
        ["contract"] = 1,
        ["op"] = "fea",
        ["work_dir"] = folder,
        ["surfaces"] = new JsonArray("bar.surface.json"),
        ["size_mm"] = sizeMm,
        ["budget_mb"] = 4000,
        ["modes"] = 2,
        ["verify_stress"] = false,
        ["verify_mesh"] = false,
        ["material"] = new JsonObject { ["e_mpa"] = EMpa, ["nu"] = Nu, ["density_g_cm3"] = DensityGCm3, ["yield_mpa"] = YieldMpa },
        ["supports"] = new JsonArray(new JsonObject { ["box_min"] = new JsonArray(-0.1, -1, -1), ["box_max"] = new JsonArray(0.1, 11, 11) }),
        ["loads"] = new JsonArray(new JsonObject { ["box_min"] = new JsonArray(99.9, -1, -1), ["box_max"] = new JsonArray(100.1, 11, 11), ["force_n"] = new JsonArray(0, 0, -100) }),
    };
}
