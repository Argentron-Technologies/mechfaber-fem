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
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Femx.Tests;

/// <summary>The worker process: its handshake, its refusals, and what happens when it goes away.</summary>
[Collection("engine")]
public sealed class WorkerTests(EngineFixture engine)
{
    /// <summary>A solve fine enough to take a second or more: time to interfere with it.</summary>
    private JsonObject SlowJob() => Bar.Cantilever(engine.Folder, 1.0);

    private JsonObject QuickJob() => Bar.Cantilever(engine.Folder, 5);

    private static async Task WaitUntilBusyAsync(FemxWorker worker)
    {
        for (var i = 0; i < 200; i++)
        {
            if ((await worker.PingAsync()).Busy)
            {
                return;
            }

            await Task.Delay(10);
        }

        Assert.Fail("the worker never became busy");
    }

    [Fact]
    public async Task TheWorkerSaysWhoItIsAndAnswersPings()
    {
        var ready = await engine.Worker.StartAsync(TestContext.Current.CancellationToken);
        Assert.True(ready.Ready);
        Assert.Equal("mechfaber-femx", ready.Program);
        Assert.Equal(FemxRuntime.ExpectedProtocol, ready.Protocol);
        Assert.Equal(1, ready.Contract);
        Assert.Equal(["fea", "thermal", "rainflow"], ready.Ops!);
        Assert.True(Process.GetProcessById(ready.Pid).Id == ready.Pid);
        var ping = await engine.Worker.PingAsync(cancellationToken: TestContext.Current.CancellationToken);
        Assert.False(ping.Busy);
    }

    [Fact]
    public async Task ARefusedJobIsAnExceptionAndTheWorkerStays()
    {
        var pid = (await engine.Worker.StartAsync(TestContext.Current.CancellationToken)).Pid;
        var missing = Bar.Cantilever(engine.Folder);
        missing["surfaces"] = new JsonArray("no-such.surface.json");
        var refused = await Assert.ThrowsAsync<FemxJobException>(() => engine.Worker.SolveAsync(missing, AnyJson.Default.JsonObject, AnyJson.Default.JsonObject, TestContext.Current.CancellationToken));
        Assert.Contains("no-such.surface.json", refused.Message);
        Assert.False(refused.Reply.Ok);

        // the raw form hands the refusal back
        var reply = await engine.Worker.SendAsync(new JsonObject { ["op"] = "no-such-op" }, TestContext.Current.CancellationToken);
        Assert.False(reply.Ok);
        Assert.Contains("unknown op", reply.Error);
        Assert.Equal(pid, engine.Worker.Ready!.Pid);
    }

    [Fact]
    public async Task AKilledWorkerFailsItsJobAndTheNextCallFindsANewOne()
    {
        await using var worker = new FemxWorker();
        var first = (await worker.StartAsync(TestContext.Current.CancellationToken)).Pid;
        var running = worker.SendAsync(SlowJob(), TestContext.Current.CancellationToken);
        var waiting = worker.SendAsync(QuickJob(), TestContext.Current.CancellationToken);
        await WaitUntilBusyAsync(worker);
        Process.GetProcessById(first).Kill();

        // the job it was solving is lost; the one waiting behind it went to the next worker
        var lost = await Assert.ThrowsAsync<FemxWorkerException>(() => running);
        Assert.Contains("stopped", lost.Message);
        var survived = await waiting;
        Assert.True(survived.Ok, survived.Error);

        Assert.Equal(1, worker.Restarts);
        Assert.NotEqual(first, worker.Ready!.Pid);
        Assert.False((await worker.PingAsync(cancellationToken: TestContext.Current.CancellationToken)).Busy);
    }

    [Fact]
    public async Task ACancelledJobStopsTheWorkerAndTheNextJobRuns()
    {
        await using var worker = new FemxWorker();
        using var cancel = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        var running = worker.SendAsync(SlowJob(), cancel.Token);
        await WaitUntilBusyAsync(worker);
        cancel.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => running);

        var next = await worker.SendAsync(QuickJob(), TestContext.Current.CancellationToken);
        Assert.True(next.Ok, next.Error);
        Assert.Equal(1, worker.Restarts);
    }

    [Fact]
    public async Task AJobPastTheMemoryCapIsStopped()
    {
        await using var worker = new FemxWorker(new FemxWorkerOptions { MemoryCapMb = 80 });
        var over = await Assert.ThrowsAsync<FemxWorkerException>(() => worker.SendAsync(SlowJob(), TestContext.Current.CancellationToken));
        Assert.Contains("80 MB cap", over.Message);
        // and the worker is there again for a job that fits
        var ping = await worker.PingAsync(cancellationToken: TestContext.Current.CancellationToken);
        Assert.False(ping.Busy);
    }

    [Fact]
    public async Task AJobPastItsTimeLimitIsStopped()
    {
        await using var worker = new FemxWorker(new FemxWorkerOptions { JobTimeout = TimeSpan.FromMilliseconds(150) });
        var late = await Assert.ThrowsAsync<FemxWorkerException>(() => worker.SendAsync(SlowJob(), TestContext.Current.CancellationToken));
        Assert.Contains("took longer", late.Message);
    }

    [Fact]
    public async Task AMissingProgramIsSaidPlainlyAndFoundOnceInstalled()
    {
        var options = new FemxWorkerOptions { ProgramPath = Path.Combine(engine.Folder, "not-here", FemxRuntime.ProgramFileName) };
        await using var worker = new FemxWorker(options);
        var missing = await Assert.ThrowsAsync<FemxWorkerException>(() => worker.PingAsync(cancellationToken: TestContext.Current.CancellationToken));
        Assert.Contains("not installed", missing.Message);
        options.ProgramPath = FemxRuntime.FindProgram();
        Assert.NotNull(options.ProgramPath);
        Assert.False((await worker.PingAsync(cancellationToken: TestContext.Current.CancellationToken)).Busy);
    }

    [Fact]
    public async Task ADisposedWorkerLeavesNoProcess()
    {
        var worker = new FemxWorker();
        var pid = (await worker.StartAsync(TestContext.Current.CancellationToken)).Pid;
        await worker.DisposeAsync();
        for (var i = 0; i < 100 && Running(pid); i++)
        {
            await Task.Delay(20, TestContext.Current.CancellationToken);
        }

        Assert.False(Running(pid));
        await Assert.ThrowsAsync<ObjectDisposedException>(() => worker.PingAsync(cancellationToken: TestContext.Current.CancellationToken));

        static bool Running(int pid)
        {
            try
            {
                return !Process.GetProcessById(pid).HasExited;
            }
            catch (ArgumentException)
            {
                return false;
            }
        }
    }
}

[JsonSerializable(typeof(JsonObject))]
internal sealed partial class AnyJson : JsonSerializerContext;
