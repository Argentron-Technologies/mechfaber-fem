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

using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization.Metadata;

namespace Femx;

/// <summary>How a <see cref="FemxWorker"/> runs the engine.</summary>
public sealed class FemxWorkerOptions
{
    /// <summary>The engine's program; null: <see cref="FemxRuntime.FindProgram"/>.</summary>
    public string? ProgramPath { get; set; }

    /// <summary>The folder the worker starts in (relative paths in jobs without a <c>work_dir</c> are read against it); null: this process's.</summary>
    public string? WorkingDirectory { get; set; }

    /// <summary>The threads its jobs run on; 0: every core.</summary>
    public int Threads { get; set; }

    /// <summary>
    /// The worker is stopped when its working set passes this many MB, and the job it was solving fails
    /// with a <see cref="FemxWorkerException"/>; 0: no cap. (A job's own <c>budget_mb</c> is the engine's
    /// polite limit on the factorization; this is the hard one on the whole process.)
    /// </summary>
    public int MemoryCapMb { get; set; }

    /// <summary>How long the worker may take to say it is ready.</summary>
    public TimeSpan StartTimeout { get; set; } = TimeSpan.FromSeconds(20);

    /// <summary>How long a job may take before the worker is stopped and the job fails; null: as long as it needs.</summary>
    public TimeSpan? JobTimeout { get; set; }

    /// <summary>
    /// How many times a job that was only WAITING in a worker that went away is sent again to the next
    /// one. (The job a worker was solving when it went away is never sent again: it fails.)
    /// </summary>
    public int MaxResends { get; set; } = 2;
}

/// <summary>
/// The engine in a process of its own, kept for the session: <c>mechfaber-femx serve</c>, a job per line
/// (femx/src/serve.rs has the wire format). Every solve goes through here - static, modal and
/// thermal - so a crash, a hang or an out-of-memory in the
/// engine never reaches the host.
/// <para>
/// The worker starts on the first call. When it goes away (crashed, killed at the memory cap or a time
/// limit, cancelled) the job it was solving fails with a <see cref="FemxWorkerException"/>, jobs that
/// were waiting behind it are sent to a new worker, and the next call finds one running. Nothing is
/// kept between jobs on either side: every job names its files.
/// </para>
/// <para>Thread-safe. Jobs run one at a time in the worker, in the order they were sent.</para>
/// </summary>
public sealed class FemxWorker : IAsyncDisposable
{
    private readonly FemxWorkerOptions _options;
    private readonly Lock _gate = new();
    private readonly SortedDictionary<long, Pending> _pending = [];
    private Session? _session;
    private long _nextId;
    private int _starts;
    private bool _disposed;

    /// <summary>A worker that starts on its first call.</summary>
    /// <param name="options">How to run it; null: the defaults.</param>
    public FemxWorker(FemxWorkerOptions? options = null)
    {
        _options = options ?? new FemxWorkerOptions();
    }

    /// <summary>A line the worker wrote to stderr (diagnostics, free text). Raised on a background thread.</summary>
    public event Action<string>? Diagnostic;

    /// <summary>How many times a worker was started after the first one.</summary>
    public int Restarts
    {
        get
        {
            lock (_gate)
            {
                return Math.Max(0, _starts - 1);
            }
        }
    }

    /// <summary>The running worker's ready line; null when none is running.</summary>
    public FemxReady? Ready
    {
        get
        {
            lock (_gate)
            {
                return _session is { Exited: false, Ready.Task.IsCompletedSuccessfully: true } s ? s.Ready.Task.Result : null;
            }
        }
    }

    /// <summary>Starts the worker now (any call would) and waits until it is ready.</summary>
    /// <param name="cancellationToken">Stops waiting.</param>
    /// <returns>Its ready line.</returns>
    /// <exception cref="FemxWorkerException">The program is not installed, or did not come up.</exception>
    public Task<FemxReady> StartAsync(CancellationToken cancellationToken = default)
    {
        Session s;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            s = EnsureSessionLocked();
        }

        return s.Ready.Task.WaitAsync(cancellationToken);
    }

    /// <summary>A job given and answered as .NET records: what a package built on this one gives its own ops by.</summary>
    /// <typeparam name="TJob">The job's record.</typeparam>
    /// <typeparam name="TResult">The result's record.</typeparam>
    /// <param name="job">The job.</param>
    /// <param name="jobInfo">How the job is written.</param>
    /// <param name="resultInfo">How the result is read.</param>
    /// <param name="cancellationToken">Stops the job (by stopping the worker).</param>
    /// <returns>The result, with the time and memory it took.</returns>
    /// <exception cref="FemxJobException">The engine refused the job.</exception>
    /// <exception cref="FemxWorkerException">The worker went away while solving it.</exception>
    public async Task<FemxAnswer<TResult>> SolveAsync<TJob, TResult>(TJob job, JsonTypeInfo<TJob> jobInfo, JsonTypeInfo<TResult> resultInfo, CancellationToken cancellationToken = default) =>
        Typed(await SendAsync(Node(job, jobInfo), cancellationToken).ConfigureAwait(false), resultInfo);

    /// <summary>
    /// Any contract-1 job (op <c>fea</c>, <c>thermal</c>, <c>rainflow</c>), as its JSON
    /// object. The answer comes back whatever it says: check <see cref="FemxReply.Ok"/>.
    /// </summary>
    /// <param name="job">The job. It is not changed; an <c>id</c> in it is replaced.</param>
    /// <param name="cancellationToken">Stops the job (by stopping the worker).</param>
    /// <returns>The engine's reply.</returns>
    /// <exception cref="FemxWorkerException">The worker went away while solving it.</exception>
    public Task<FemxReply> SendAsync(JsonObject job, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(job);
        return SendCoreAsync((JsonObject)job.DeepClone(), isJob: true, _options.JobTimeout, cancellationToken);
    }

    /// <summary>Any contract-1 job, as JSON text (what a job file holds).</summary>
    /// <param name="jobJson">The job.</param>
    /// <param name="cancellationToken">Stops the job (by stopping the worker).</param>
    /// <returns>The engine's reply.</returns>
    /// <exception cref="FemxException">The text is not a JSON object.</exception>
    /// <exception cref="FemxWorkerException">The worker went away while solving it.</exception>
    public Task<FemxReply> SendAsync(string jobJson, CancellationToken cancellationToken = default)
    {
        JsonObject? job;
        try
        {
            job = JsonNode.Parse(jobJson) as JsonObject;
        }
        catch (JsonException e)
        {
            throw new FemxException($"the job is not valid JSON: {e.Message}", e);
        }

        return SendCoreAsync(job ?? throw new FemxException("a job is a JSON object"), isJob: true, _options.JobTimeout, cancellationToken);
    }

    /// <summary>
    /// Asks the worker whether it is there. It answers at once, whatever it is solving: no answer within
    /// the time means it hangs (<see cref="Stop"/> it; the next call starts another).
    /// </summary>
    /// <param name="timeout">How long to wait; null: 5 s.</param>
    /// <param name="cancellationToken">Stops waiting.</param>
    /// <returns>What it is doing.</returns>
    /// <exception cref="TimeoutException">No answer in time.</exception>
    /// <exception cref="FemxWorkerException">The worker went away, or could not be started.</exception>
    public async Task<FemxPing> PingAsync(TimeSpan? timeout = null, CancellationToken cancellationToken = default)
    {
        var limit = timeout ?? TimeSpan.FromSeconds(5);
        FemxReply reply;
        try
        {
            reply = await SendCoreAsync(new JsonObject { ["op"] = "ping" }, isJob: false, null, cancellationToken).WaitAsync(limit, cancellationToken).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            throw new TimeoutException($"the FEM worker did not answer a ping in {limit.TotalSeconds:0.#} s");
        }

        return reply.Result.ValueKind == JsonValueKind.Object ? reply.Result.Deserialize(FemxJson.Default.FemxPing) ?? new FemxPing() : new FemxPing();
    }

    /// <summary>
    /// Stops the running worker, if there is one. The job it was solving fails with a
    /// <see cref="FemxWorkerException"/>; jobs waiting behind it go to the next worker.
    /// </summary>
    /// <param name="reason">Why, for the failed job's message.</param>
    public void Stop(string reason = "the FEM worker was stopped by the host")
    {
        Session? s;
        lock (_gate)
        {
            s = _session;
        }

        if (s is not null)
        {
            Kill(s, reason, blame: null);
        }
    }

    /// <summary>Asks the worker to exit, stops it if it does not, and fails whatever was still owed an answer.</summary>
    public async ValueTask DisposeAsync()
    {
        Session? s;
        List<Pending> owed;
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            s = _session;
            _session = null;
            owed = [.. _pending.Values];
            _pending.Clear();
        }

        foreach (var p in owed)
        {
            p.Done.TrySetException(new ObjectDisposedException(nameof(FemxWorker)));
        }

        if (s is null || s.Exited)
        {
            return;
        }

        s.KillReason ??= "the FEM worker was closed";
        s.Write("{\"op\":\"exit\"}");
        try
        {
            await s.Process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(2)).ConfigureAwait(false);
        }
        catch (Exception e) when (e is TimeoutException or InvalidOperationException)
        {
            Kill(s, "the FEM worker was closed", blame: null);
        }
    }

    // ------------------------------------------------------------------ requests

    private static JsonObject Node<T>(T job, JsonTypeInfo<T> info) => JsonSerializer.SerializeToNode(job, info)!.AsObject();

    private static FemxAnswer<T> Typed<T>(FemxReply reply, JsonTypeInfo<T> info)
    {
        if (!reply.Ok)
        {
            throw new FemxJobException(reply.Error ?? "the engine refused the job", reply);
        }

        try
        {
            var result = reply.Result.ValueKind == JsonValueKind.Object ? reply.Result.Deserialize(info) : default;
            return new FemxAnswer<T>(result ?? throw new FemxException("the engine's reply has no result"), reply.ElapsedMs, reply.PeakMb);
        }
        catch (JsonException e)
        {
            throw new FemxException($"the engine's result could not be read: {e.Message}", e);
        }
    }

    private async Task<FemxReply> SendCoreAsync(JsonObject job, bool isJob, TimeSpan? timeout, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Pending p;
        Session s;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var id = ++_nextId;
            job["id"] = id;
            p = new Pending(id, job.ToJsonString(), isJob);
            _pending[id] = p;
            s = EnsureSessionLocked();
        }

        _ = DispatchAsync(p, s);

        using var cancelled = cancellationToken.Register(() => Abandon(p, "the job was cancelled", () => p.Done.TrySetCanceled(cancellationToken)));
        using var late = timeout is { } t ? new CancellationTokenSource(t) : null;
        using var timedOut = late?.Token.Register(() =>
        {
            var why = $"the job took longer than {timeout!.Value.TotalSeconds:0.#} s; the FEM worker was stopped";
            Abandon(p, why, () => p.Done.TrySetException(new FemxWorkerException(why)));
        });
        return await p.Done.Task.ConfigureAwait(false);
    }

    /// <summary>Sends a request once its worker is ready.</summary>
    private async Task DispatchAsync(Pending p, Session s)
    {
        try
        {
            await s.Ready.Task.ConfigureAwait(false);
        }
        catch (Exception e)
        {
            // this worker never came up: the request has no one to go to (the next call tries again)
            lock (_gate)
            {
                if (!_pending.Remove(p.Id))
                {
                    return;
                }
            }

            p.Done.TrySetException(e);
            return;
        }

        lock (_gate)
        {
            if (!_pending.ContainsKey(p.Id))
            {
                return;
            }

            p.Sent = s;
            p.Sends++;
            if (s.Exited)
            {
                // it went away between its ready line and now; its exit was handled without this request
                p.Sent = null;
                if (_disposed)
                {
                    return;
                }

                s = EnsureSessionLocked();
                _ = DispatchAsync(p, s);
                return;
            }
        }

        // a failed write means the worker is on its way out: its exit handler finds this request
        s.Write(p.Line);
    }

    /// <summary>Gives a request up (cancelled, out of time): its worker is stopped when it had the request.</summary>
    private void Abandon(Pending p, string reason, Action settle)
    {
        Session? sent;
        lock (_gate)
        {
            if (!_pending.Remove(p.Id))
            {
                return;
            }

            sent = p.Sent;
        }

        // there is no cancel on the wire: a job stops when its process does. A ping is just dropped.
        if (p.IsJob && sent is { Exited: false })
        {
            Kill(sent, reason, p.Id);
        }

        settle();
    }

    // ------------------------------------------------------------------ the process

    private Session EnsureSessionLocked()
    {
        if (_session is { Exited: false } running)
        {
            return running;
        }

        _starts++;
        var s = new Session();
        _session = s;
        var program = _options.ProgramPath ?? FemxRuntime.FindProgram();
        if (program is null || !File.Exists(program))
        {
            s.Exited = true;
            s.Ready.TrySetException(new FemxWorkerException($"the FEM engine's program ({Path.GetFileName(_options.ProgramPath) ?? FemxRuntime.ProgramFileName}) is not installed{(program is null ? "" : $" at {program}")}"));
            return s;
        }

        try
        {
            if (!OperatingSystem.IsWindows())
            {
                // a package's files arrive without their executable bit
                var mode = File.GetUnixFileMode(program);
                if ((mode & UnixFileMode.UserExecute) == 0)
                {
                    File.SetUnixFileMode(program, mode | UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute);
                }
            }

            var info = new ProcessStartInfo(program)
            {
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
                StandardInputEncoding = new UTF8Encoding(false),
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
            };
            if (_options.WorkingDirectory is { Length: > 0 } folder)
            {
                info.WorkingDirectory = folder;
            }

            info.ArgumentList.Add("serve");
            if (_options.Threads > 0)
            {
                info.ArgumentList.Add("--threads");
                info.ArgumentList.Add(_options.Threads.ToString(System.Globalization.CultureInfo.InvariantCulture));
            }

            s.Process = Process.Start(info) ?? throw new InvalidOperationException("no process was started");
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException or IOException or UnauthorizedAccessException)
        {
            s.Exited = true;
            s.Ready.TrySetException(new FemxWorkerException($"the FEM engine's program at {program} could not be started: {e.Message}"));
            return s;
        }

        _ = ReadAsync(s);
        _ = ReadDiagnosticsAsync(s);
        _ = WatchAsync(s);
        return s;
    }

    private async Task ReadAsync(Session s)
    {
        try
        {
            var first = await s.Process.StandardOutput.ReadLineAsync().ConfigureAwait(false);
            FemxReady? ready = null;
            try
            {
                ready = first is null ? null : JsonSerializer.Deserialize(first, FemxJson.Default.FemxReady);
            }
            catch (JsonException)
            {
            }

            if (ready is not { Ready: true })
            {
                Kill(s, $"the FEM worker did not say it was ready (it said: {first ?? "nothing"})", blame: null);
            }
            else if (ready.Protocol != FemxRuntime.ExpectedProtocol)
            {
                Kill(s, $"the FEM worker speaks protocol {ready.Protocol}; Femx.NET expects {FemxRuntime.ExpectedProtocol}", blame: null);
            }
            else
            {
                s.Ready.TrySetResult(ready);
                while (await s.Process.StandardOutput.ReadLineAsync().ConfigureAwait(false) is { } line)
                {
                    OnLine(line);
                }
            }
        }
        catch (Exception e) when (e is IOException or ObjectDisposedException or InvalidOperationException)
        {
        }

        try
        {
            await s.Process.WaitForExitAsync().ConfigureAwait(false);
        }
        catch (InvalidOperationException)
        {
        }

        OnExit(s);
    }

    private async Task ReadDiagnosticsAsync(Session s)
    {
        try
        {
            while (await s.Process.StandardError.ReadLineAsync().ConfigureAwait(false) is { } line)
            {
                s.Remember(line);
                try
                {
                    Diagnostic?.Invoke(line);
                }
                catch (Exception)
                {
                    // a listener's failure is not the worker's
                }
            }
        }
        catch (Exception e) when (e is IOException or ObjectDisposedException or InvalidOperationException)
        {
        }
    }

    /// <summary>The start's time limit, then the memory cap.</summary>
    private async Task WatchAsync(Session s)
    {
        try
        {
            await s.Ready.Task.WaitAsync(_options.StartTimeout).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            Kill(s, $"the FEM worker was not ready after {_options.StartTimeout.TotalSeconds:0.#} s", blame: null);
            return;
        }
        catch (Exception)
        {
            return;
        }

        if (_options.MemoryCapMb <= 0)
        {
            return;
        }

        var cap = (long)_options.MemoryCapMb * 1024 * 1024;
        while (!s.Exited)
        {
            await Task.Delay(200).ConfigureAwait(false);
            try
            {
                s.Process.Refresh();
                if (!s.Process.HasExited && s.Process.WorkingSet64 > cap)
                {
                    Kill(s, $"the FEM worker was stopped at {s.Process.WorkingSet64 / (1024 * 1024)} MB, over the {_options.MemoryCapMb} MB cap", blame: null);
                    return;
                }
            }
            catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
            {
                return;
            }
        }
    }

    private void OnLine(string line)
    {
        long id;
        FemxReply? reply;
        try
        {
            using var doc = JsonDocument.Parse(line);
            if (doc.RootElement.ValueKind != JsonValueKind.Object || !doc.RootElement.TryGetProperty("id", out var idElement) || idElement.ValueKind != JsonValueKind.Number)
            {
                // an answer to a line the worker could not read: it names no request
                try
                {
                    Diagnostic?.Invoke(line);
                }
                catch (Exception)
                {
                }

                return;
            }

            id = idElement.GetInt64();
            reply = doc.RootElement.Deserialize(FemxJson.Default.FemxReply);
        }
        catch (Exception e) when (e is JsonException or FormatException)
        {
            return;
        }

        Pending? p;
        lock (_gate)
        {
            if (!_pending.Remove(id, out p))
            {
                return;
            }
        }

        p.Done.TrySetResult(reply ?? new FemxReply { Ok = false, Error = "the engine's reply is empty" });
    }

    private void OnExit(Session s)
    {
        int? code = null;
        try
        {
            code = s.Process.ExitCode;
        }
        catch (InvalidOperationException)
        {
        }

        var tail = s.Tail();
        var why = s.KillReason ?? $"the FEM worker stopped (exit code {code?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "unknown"}) while this job was running";
        s.Ready.TrySetException(new FemxWorkerException(s.KillReason ?? $"the FEM worker stopped before it was ready (exit code {code?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "unknown"})", code, tail));

        var failed = new List<(Pending Request, string Why)>();
        var again = new List<Pending>();
        Session? next = null;
        lock (_gate)
        {
            s.Exited = true;
            if (_session == s)
            {
                _session = null;
            }

            var mine = _pending.Values.Where(p => p.Sent == s).ToList();
            // jobs run in the order they were sent: the oldest is the one it was solving
            var blamed = s.Blame ?? mine.FirstOrDefault(p => p.IsJob)?.Id;
            foreach (var p in mine)
            {
                if (!p.IsJob || p.Id == blamed || _disposed)
                {
                    _pending.Remove(p.Id);
                    failed.Add((p, why));
                }
                else if (p.Sends > _options.MaxResends)
                {
                    _pending.Remove(p.Id);
                    failed.Add((p, $"the FEM worker went away {p.Sends} times with this job waiting in it; the last time: {why}"));
                }
                else
                {
                    p.Sent = null;
                    again.Add(p);
                }
            }

            if (again.Count > 0)
            {
                next = EnsureSessionLocked();
            }
        }

        foreach (var (request, reason) in failed)
        {
            request.Done.TrySetException(new FemxWorkerException(reason, code, tail));
        }

        foreach (var p in again)
        {
            _ = DispatchAsync(p, next!);
        }

        s.Process.Dispose();
    }

    private static void Kill(Session s, string reason, long? blame)
    {
        s.KillReason ??= reason;
        s.Blame ??= blame;
        try
        {
            if (!s.Process.HasExited)
            {
                s.Process.Kill(entireProcessTree: true);
            }
        }
        catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
        {
        }
    }

    private sealed class Pending(long id, string line, bool isJob)
    {
        public long Id { get; } = id;

        public string Line { get; } = line;

        public bool IsJob { get; } = isJob;

        /// <summary>The worker that has it; null while it waits for one.</summary>
        public Session? Sent { get; set; }

        public int Sends { get; set; }

        public TaskCompletionSource<FemxReply> Done { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    private sealed class Session
    {
        private readonly Lock _write = new();
        private readonly Queue<string> _tail = new();

        public Process Process { get; set; } = null!;

        public TaskCompletionSource<FemxReady> Ready { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public volatile bool Exited;

        /// <summary>Why this side stopped it; null when it went by itself.</summary>
        public volatile string? KillReason;

        /// <summary>The request the stop is for; null: the one it was solving.</summary>
        public long? Blame { get; set; }

        public bool Write(string line)
        {
            lock (_write)
            {
                try
                {
                    Process.StandardInput.Write(line + "\n");
                    Process.StandardInput.Flush();
                    return true;
                }
                catch (Exception e) when (e is IOException or ObjectDisposedException or InvalidOperationException)
                {
                    return false;
                }
            }
        }

        public void Remember(string line)
        {
            lock (_tail)
            {
                _tail.Enqueue(line);
                while (_tail.Count > 40)
                {
                    _tail.Dequeue();
                }
            }
        }

        public string Tail()
        {
            lock (_tail)
            {
                return string.Join('\n', _tail);
            }
        }
    }
}
