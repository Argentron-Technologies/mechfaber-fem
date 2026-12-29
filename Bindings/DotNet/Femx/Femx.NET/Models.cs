// mechfaber-femx: MechFaber's finite element engine
// Copyright (c) 2026-27 Argentron Technologies Private Limited,
// to the extent copyright applies.
// SPDX-License-Identifier: AGPL-3.0-only
//
// This file is part of mechfaber-femx, which is free software: you can redistribute it
// and/or modify it under the terms of the GNU Affero General Public License, version 3
// only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
// WARRANTY; see the file LICENSE for more details.
//
// Alternatively, this file may be used under the terms of a written commercial licence
// agreement with Argentron Technologies Private Limited. See the file NOTICE.

using System.Text.Json;
using System.Text.Json.Serialization;

namespace Femx;

// The worker's lines, as the engine writes them (femx/src/serve.rs). The JSON names are the wire's; these
// records only give them .NET names.

/// <summary>Two parts that touch, of which the job does not say how they are joined (0.23.0).</summary>
public sealed record FemxUnsaid
{
    /// <summary>The two parts.</summary>
    [JsonPropertyName("parts")] public IReadOnlyList<string> Parts { get; init; } = [];

    /// <summary>How much of their faces touches (mm²).</summary>
    [JsonPropertyName("touching_mm2")] public double TouchingMm2 { get; init; }

    /// <summary>A point of it (mm).</summary>
    [JsonPropertyName("at_mm")] public double[]? AtMm { get; init; }
}

/// <summary>The worker's first line: who it is.</summary>
public sealed record FemxReady
{
    /// <summary>True on a ready line.</summary>
    [JsonPropertyName("ready")] public bool Ready { get; init; }

    /// <summary>mechfaber-femx.</summary>
    [JsonPropertyName("program")] public string? Program { get; init; }

    /// <summary>The engine's version.</summary>
    [JsonPropertyName("version")] public string? Version { get; init; }

    /// <summary>The wire protocol it speaks.</summary>
    [JsonPropertyName("protocol")] public int Protocol { get; init; }

    /// <summary>The job contract it speaks.</summary>
    [JsonPropertyName("contract")] public int Contract { get; init; }

    /// <summary>Its process id.</summary>
    [JsonPropertyName("pid")] public int Pid { get; init; }

    /// <summary>The threads its jobs run on.</summary>
    [JsonPropertyName("threads")] public int Threads { get; init; }

    /// <summary>The ops it takes.</summary>
    [JsonPropertyName("ops")] public IReadOnlyList<string>? Ops { get; init; }
}

/// <summary>The worker's answer to a ping.</summary>
public sealed record FemxPing
{
    /// <summary>A job is running or waiting.</summary>
    [JsonPropertyName("busy")] public bool Busy { get; init; }

    /// <summary>How many jobs wait behind the running one.</summary>
    [JsonPropertyName("queued")] public int Queued { get; init; }

    /// <summary>How many jobs this worker has answered.</summary>
    [JsonPropertyName("done")] public int Done { get; init; }

    /// <summary>The memory it holds now (MB).</summary>
    [JsonPropertyName("live_mb")] public double LiveMb { get; init; }

    /// <summary>What the running job is doing ("meshing", "factorising", ...); null when none runs.</summary>
    [JsonPropertyName("stage")] public string? Stage { get; init; }

    /// <summary>How long it has been at that (ms).</summary>
    [JsonPropertyName("stage_ms")] public double? StageMs { get; init; }

    /// <summary>Where the stage counts its work, how much it has done, as far as
    /// the stage counts it. Null where it does not count.</summary>
    [JsonPropertyName("stage_done")] public long? StageDone { get; init; }

    /// <summary>How much work the stage has in all (see <see cref="StageDone"/>).</summary>
    [JsonPropertyName("stage_total")] public long? StageTotal { get; init; }
}

/// <summary>The engine's answer to a job, as contract 1 writes it.</summary>
public sealed record FemxReply
{
    /// <summary>The job has an answer.</summary>
    [JsonPropertyName("ok")] public bool Ok { get; init; }

    /// <summary>Why not, for a person.</summary>
    [JsonPropertyName("error")] public string? Error { get; init; }

    /// <summary>The job's wall time (ms).</summary>
    [JsonPropertyName("elapsed_ms")] public double ElapsedMs { get; init; }

    /// <summary>The job's peak memory (MB).</summary>
    [JsonPropertyName("peak_mb")] public double PeakMb { get; init; }

    /// <summary>The result (an object; undefined when there is none). A refusal may carry one too.</summary>
    [JsonPropertyName("result")] public JsonElement Result { get; init; }

    /// <summary>The touching faces a refusal of parts that could not all be bonded is about (0.22.0), every pair; empty
    /// for any other reply.</summary>
    [JsonIgnore] public IReadOnlyList<FemxUnbonded> Unbonded =>
        Result.ValueKind == JsonValueKind.Object && Result.TryGetProperty("unbonded", out var pairs) && pairs.ValueKind == JsonValueKind.Array
            ? pairs.Deserialize(FemxJson.Default.IReadOnlyListFemxUnbonded) ?? []
            : [];

    /// <summary>The parts a refusal says touch without the job saying how they are joined (0.23.0), every pair; empty for any
    /// other reply.</summary>
    [JsonIgnore] public IReadOnlyList<FemxUnsaid> Unsaid =>
        Result.ValueKind == JsonValueKind.Object && Result.TryGetProperty("unsaid", out var pairs) && pairs.ValueKind == JsonValueKind.Array
            ? pairs.Deserialize(FemxJson.Default.IReadOnlyListFemxUnsaid) ?? []
            : [];
}

/// <summary>Two touching faces that could not be given one mesh (0.22.0).</summary>
public sealed record FemxUnbonded
{
    /// <summary>One of the faces.</summary>
    [JsonPropertyName("first")] public required FemxUnbondedFace First { get; init; }

    /// <summary>The face of the other part.</summary>
    [JsonPropertyName("second")] public required FemxUnbondedFace Second { get; init; }

    /// <summary>A point where the two touch (mm, as the surfaces are given); null when none was found.</summary>
    [JsonPropertyName("at_mm")] public IReadOnlyList<double>? AtMm { get; init; }

    /// <summary>"outlines": they overlap in part, and could not be cut along each other's outline. "remesh": the parts' skins could
    /// not be meshed together. "open_boundary": with the faces shared, a part's skin did not close.</summary>
    [JsonPropertyName("reason")] public string? Reason { get; init; }

    /// <summary>The same for a person, with what is known of it.</summary>
    [JsonPropertyName("why")] public string? Why { get; init; }

    /// <summary>Where it went wrong (mm): often an edge where a third part meets these two. Null when not known.</summary>
    [JsonPropertyName("fault_mm")] public IReadOnlyList<double>? FaultMm { get; init; }
}

/// <summary>A face of one of the job's solids (0.22.0).</summary>
public sealed record FemxUnbondedFace
{
    /// <summary>The solid: its place in the job's surfaces, from 0.</summary>
    [JsonPropertyName("solid")] public int Solid { get; init; }

    /// <summary>Its name in the job's parts; null when the job names none.</summary>
    [JsonPropertyName("part")] public string? Part { get; init; }

    /// <summary>The face, as the solid's surface file numbers them, from 0.</summary>
    [JsonPropertyName("face")] public int Face { get; init; }
}

/// <summary>A job's typed result with the reply it came in.</summary>
/// <typeparam name="T">The result's type.</typeparam>
/// <param name="Result">The result.</param>
/// <param name="ElapsedMs">The job's wall time (ms).</param>
/// <param name="PeakMb">The job's peak memory (MB).</param>
public sealed record FemxAnswer<T>(T Result, double ElapsedMs, double PeakMb);

/// <summary>The serializer's metadata, generated: no reflection, safe to trim and to compile ahead of time.</summary>
[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(FemxReady))]
[JsonSerializable(typeof(FemxPing))]
[JsonSerializable(typeof(FemxReply))]
[JsonSerializable(typeof(IReadOnlyList<FemxUnbonded>))]
[JsonSerializable(typeof(IReadOnlyList<FemxUnsaid>))]
public sealed partial class FemxJson : JsonSerializerContext;
