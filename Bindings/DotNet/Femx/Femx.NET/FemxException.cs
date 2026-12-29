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

namespace Femx;

/// <summary>The engine could not do what was asked. The message is written for a person.</summary>
public class FemxException : Exception
{
    /// <summary>A failure with its reason.</summary>
    /// <param name="message">Why, for a person.</param>
    public FemxException(string message)
        : base(message)
    {
    }

    /// <summary>A failure with its reason and what caused it.</summary>
    /// <param name="message">Why, for a person.</param>
    /// <param name="inner">The cause.</param>
    public FemxException(string message, Exception inner)
        : base(message, inner)
    {
    }
}

/// <summary>
/// The engine answered a job with <c>ok: false</c>: it ran, and refused (a part that cannot be meshed, a
/// factorization past the memory budget, a missing file). The worker is still running.
/// </summary>
public sealed class FemxJobException : FemxException
{
    /// <summary>A refusal.</summary>
    /// <param name="message">The engine's reason.</param>
    /// <param name="reply">The whole reply, which may carry a partial result.</param>
    public FemxJobException(string message, FemxReply reply)
        : base(message)
    {
        Reply = reply;
    }

    /// <summary>The engine's whole reply.</summary>
    public FemxReply Reply { get; }
}

/// <summary>
/// The worker process went away while this job was owed an answer: it crashed, ran out of memory, was
/// stopped at the memory cap or the time limit, or could not be started. Nothing is lost but the job:
/// the next call starts a new worker.
/// </summary>
public sealed class FemxWorkerException : FemxException
{
    /// <summary>A lost worker.</summary>
    /// <param name="message">What happened, for a person.</param>
    /// <param name="exitCode">The process's exit code, when it had one.</param>
    /// <param name="diagnostics">The last lines the worker wrote to stderr.</param>
    public FemxWorkerException(string message, int? exitCode = null, string? diagnostics = null)
        : base(message)
    {
        ExitCode = exitCode;
        Diagnostics = diagnostics ?? string.Empty;
    }

    /// <summary>The process's exit code; null when it never started.</summary>
    public int? ExitCode { get; }

    /// <summary>The last lines the worker wrote to stderr (may be empty).</summary>
    public string Diagnostics { get; }
}
