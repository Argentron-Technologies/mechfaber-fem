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

//! The iterative solve on the GPU, beside the CPU: preconditioned conjugate gradients in single
//! precision on the device (wgpu: Metal, Vulkan, DX12), inside a double-precision correction on
//! the CPU, so the answer meets the same tolerance as the CPU's own solve.
//!
//! **Measured (Apple M6, unified memory, 2026-12-16): not useful there, so not used by default.**
//! Per iteration the device was no faster than the CPU's 12 threads (0.33 vs 0.42 ms at 27k
//! unknowns, 2.61 vs 2.66 ms at 287k): the product is bound by memory bandwidth, which an
//! integrated GPU shares with the CPU. And single precision cannot give a useful correction on a
//! stiffness matrix this ill-conditioned (its iterations match the CPU's double-precision CG to
//! seven digits at first, but the rounding builds up until the correction returned is no better
//! than none). So the job's "gpu": "auto" (the default) solves on the CPU, and "gpu": "on" runs
//! this path for trials (finishing on the CPU, so never less accurate). Worth revisiting on a
//! discrete GPU (several times a CPU's memory bandwidth) with emulated double precision.
//!
//! **Why only here.** A GPU pays where the work is a few big, regular, memory-bound sweeps: the
//! conjugate gradients' matrix-vector product is exactly that, and it is what a model too big to
//! factor spends its time on. Meshing (branchy, sequential), the direct Cholesky (GPUs on Macs and
//! WGSL have no double precision, and a single-precision factor is not accurate enough for FEA)
//! and the modes and buckling (which reuse that factor) stay on the CPU; assembly and stress
//! evaluation take milliseconds there already.
//!
//! **Mixed precision (iterative refinement).** With x the double-precision answer on the CPU:
//! r = b - A x in double precision; the device solves A d = r / |r| to a relative 1e-5 in single
//! precision; x += |r| d; again, until |r| <= tol |b| (two or three rounds). A round that does not
//! gain hands over to the CPU's conjugate gradients from where it got to, so the GPU can only
//! make a solve faster, never wrong.
//!
//! **On the device.** One command buffer holds 16 iterations: the product, the nodal 3 x 3 block
//! preconditioner (the CPU's), the dot products reduced on the device into a small scalar buffer
//! that the next kernels read (alpha and beta never leave the device), and the updates. The CPU
//! reads one number (|r|^2) per batch to decide when to stop.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use wgpu::util::DeviceExt;

use crate::assembly::LowerCsc;

const WG: u32 = 256;
/// Workgroups of the dot products (a grid-stride loop), reduced on the device by one more.
const DOT_GROUPS: u32 = 256;
/// Iterations recorded in one command buffer between convergence reads.
const BATCH: usize = 16;
/// Relative tolerance of one single-precision inner round: what single precision reliably reaches
/// on a stiffness matrix (asking 1e-5 stalled at 11-23k iterations); the double-precision
/// correction carries the answer to the full tolerance in a few rounds.
const INNER_TOL: f64 = 1e-3;
/// An inner round stops when |r| has not fallen by 10% over this many iterations (single
/// precision has stalled; preconditioned CG's |r| rises and falls, so the window is long).
const STALL_WINDOW: usize = 2000;
/// Bindings the kernels use (the device must allow this many storage buffers per stage).
const STORAGE_BUFFERS: u32 = 11;

const SHADER: &str = r#"
struct Params { n: u32, nodes: u32, bs: u32, nwg: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rowptr: array<u32>;
@group(0) @binding(2) var<storage, read> col: array<u32>;
@group(0) @binding(3) var<storage, read> val: array<f32>;
@group(0) @binding(4) var<storage, read> minv: array<f32>;
@group(0) @binding(5) var<storage, read_write> x: array<f32>;
@group(0) @binding(6) var<storage, read_write> r: array<f32>;
@group(0) @binding(7) var<storage, read_write> z: array<f32>;
@group(0) @binding(8) var<storage, read_write> p: array<f32>;
@group(0) @binding(9) var<storage, read_write> q: array<f32>;
@group(0) @binding(10) var<storage, read_write> part: array<f32>;
@group(0) @binding(11) var<storage, read_write> s: array<f32>;
// s: 0 rz, 1 pq, 2 alpha, 3 beta, 4 rr

var<workgroup> sh0: array<f32, 256>;
var<workgroup> sh1: array<f32, 256>;

@compute @workgroup_size(256)
fn spmv(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.n) { return; }
    var acc = 0.0;
    let end = rowptr[i + 1u];
    for (var k = rowptr[i]; k < end; k = k + 1u) {
        acc = acc + val[k] * p[col[k]];
    }
    q[i] = acc;
}

@compute @workgroup_size(256)
fn precond(@builtin(global_invocation_id) g: vec3<u32>) {
    if (P.bs == 3u) {
        let k = g.x;
        if (k >= P.nodes) { return; }
        let b = 9u * k;
        let o = 3u * k;
        let r0 = r[o];
        let r1 = r[o + 1u];
        let r2 = r[o + 2u];
        z[o] = minv[b] * r0 + minv[b + 1u] * r1 + minv[b + 2u] * r2;
        z[o + 1u] = minv[b + 3u] * r0 + minv[b + 4u] * r1 + minv[b + 5u] * r2;
        z[o + 2u] = minv[b + 6u] * r0 + minv[b + 7u] * r1 + minv[b + 8u] * r2;
    } else {
        let i = g.x;
        if (i >= P.n) { return; }
        z[i] = minv[i] * r[i];
    }
}

@compute @workgroup_size(256)
fn dot_pq(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    var a = 0.0;
    let stride = P.nwg * 256u;
    for (var i = g.x; i < P.n; i = i + stride) { a = a + p[i] * q[i]; }
    sh0[l.x] = a;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h = h >> 1u) {
        if (l.x < h) { sh0[l.x] = sh0[l.x] + sh0[l.x + h]; }
        workgroupBarrier();
    }
    if (l.x == 0u) { part[w.x] = sh0[0]; }
}

@compute @workgroup_size(256)
fn dot_rz_rr(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    var a = 0.0;
    var b = 0.0;
    let stride = P.nwg * 256u;
    for (var i = g.x; i < P.n; i = i + stride) {
        a = a + r[i] * z[i];
        b = b + r[i] * r[i];
    }
    sh0[l.x] = a;
    sh1[l.x] = b;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h = h >> 1u) {
        if (l.x < h) {
            sh0[l.x] = sh0[l.x] + sh0[l.x + h];
            sh1[l.x] = sh1[l.x] + sh1[l.x + h];
        }
        workgroupBarrier();
    }
    if (l.x == 0u) {
        part[w.x] = sh0[0];
        part[P.nwg + w.x] = sh1[0];
    }
}

fn sum_parts(l: u32, base: u32) {
    var a = 0.0;
    for (var i = l; i < P.nwg; i = i + 256u) { a = a + part[base + i]; }
    sh0[l] = a;
}

@compute @workgroup_size(256)
fn finish_alpha(@builtin(local_invocation_id) l: vec3<u32>) {
    sum_parts(l.x, 0u);
    workgroupBarrier();
    for (var h = 128u; h > 0u; h = h >> 1u) {
        if (l.x < h) { sh0[l.x] = sh0[l.x] + sh0[l.x + h]; }
        workgroupBarrier();
    }
    if (l.x == 0u) {
        s[1] = sh0[0];
        s[2] = select(0.0, s[0] / sh0[0], sh0[0] != 0.0);
    }
}

@compute @workgroup_size(256)
fn finish_beta(@builtin(local_invocation_id) l: vec3<u32>) {
    sum_parts(l.x, 0u);
    var b = 0.0;
    for (var i = l.x; i < P.nwg; i = i + 256u) { b = b + part[P.nwg + i]; }
    sh1[l.x] = b;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h = h >> 1u) {
        if (l.x < h) {
            sh0[l.x] = sh0[l.x] + sh0[l.x + h];
            sh1[l.x] = sh1[l.x] + sh1[l.x + h];
        }
        workgroupBarrier();
    }
    if (l.x == 0u) {
        s[3] = select(0.0, sh0[0] / s[0], s[0] != 0.0);
        s[0] = sh0[0];
        s[4] = sh1[0];
    }
}

@compute @workgroup_size(256)
fn update_xr(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.n) { return; }
    let a = s[2];
    x[i] = x[i] + a * p[i];
    r[i] = r[i] - a * q[i];
}

@compute @workgroup_size(256)
fn update_p(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.n) { return; }
    p[i] = z[i] + s[3] * p[i];
}

@compute @workgroup_size(256)
fn copy_zp(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.n) { return; }
    p[i] = z[i];
}
"#;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    layout: wgpu::BindGroupLayout,
    pipes: Vec<(&'static str, wgpu::ComputePipeline)>,
}

/// The process's GPU, opened at its first use; None when there is none fit for the solve.
fn gpu() -> Option<&'static Gpu> {
    static G: OnceLock<Option<Gpu>> = OnceLock::new();
    G.get_or_init(|| open().ok()).as_ref()
}

/// Whether a GPU is there (and the name the result reports).
pub fn adapter_name() -> Option<String> {
    gpu().map(|g| g.name.clone())
}

fn open() -> Result<Gpu, String> {
    let backends = wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    // a hardware GPU only: discrete first, then integrated (Apple silicon's), never a software one
    let rank = |t: wgpu::DeviceType| match t {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        _ => 9,
    };
    let adapter = adapters.into_iter().filter(|a| rank(a.get_info().device_type) < 9).min_by_key(|a| rank(a.get_info().device_type)).ok_or("no hardware GPU")?;
    let have = adapter.limits();
    if have.max_storage_buffers_per_shader_stage < STORAGE_BUFFERS {
        return Err(format!("the GPU allows {} storage buffers per stage, the solve needs {STORAGE_BUFFERS}", have.max_storage_buffers_per_shader_stage));
    }
    let mut limits = wgpu::Limits::default().using_resolution(have.clone());
    limits.max_buffer_size = have.max_buffer_size;
    limits.max_storage_buffer_binding_size = have.max_storage_buffer_binding_size;
    limits.max_storage_buffers_per_shader_stage = STORAGE_BUFFERS;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("mechfaber-fem solve"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..Default::default()
    }))
    .map_err(|e| format!("the GPU would not open: {e}"))?;
    let info = adapter.get_info();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("mechfaber-fem pcg"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }];
    for b in 1..=4 {
        entries.push(storage(b, true));
    }
    for b in 5..=11 {
        entries.push(storage(b, false));
    }
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("mechfaber-fem pcg"), entries: &entries });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("mechfaber-fem pcg"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
    let names = ["spmv", "precond", "dot_pq", "dot_rz_rr", "finish_alpha", "finish_beta", "update_xr", "update_p", "copy_zp"];
    let pipes = names
        .iter()
        .map(|&name| {
            let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            (name, p)
        })
        .collect();
    Ok(Gpu { device, queue, name: format!("{} ({:?})", info.name, info.backend), layout, pipes })
}

impl Gpu {
    fn pipe(&self, name: &str) -> &wgpu::ComputePipeline {
        // every name asked for is one of those made in `open`
        &self.pipes.iter().find(|(n, _)| *n == name).unwrap_or(&self.pipes[0]).1
    }

    fn read(&self, src: &wgpu::Buffer, bytes: u64) -> Result<Vec<f32>, String> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mechfaber-fem readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mechfaber-fem readback") });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
        let done = self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::Wait { submission_index: Some(done), timeout: Some(Duration::from_secs(120)) })
            .map_err(|e| format!("the GPU did not answer: {e}"))?;
        rx.recv_timeout(Duration::from_secs(120)).map_err(|_| "the GPU readback did not complete".to_string())?.map_err(|e| format!("GPU readback: {e}"))?;
        let mapped = slice.get_mapped_range().map_err(|e| format!("GPU readback: {e}"))?;
        let out = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        Ok(out)
    }
}

/// What a GPU solve did.
pub struct Outcome {
    pub iterations: usize,
    pub rounds: usize,
    pub residual: f64,
    pub device: String,
}

/// Solve the symmetric positive definite system of `m` for `b` into `x` (which starts at zero) to
/// a relative residual `tol`, within `max_iter` device iterations and `budget_s` seconds.
/// Err(why) when the GPU is not there or not fit (the caller solves on the CPU); Ok with the
/// residual reached, which the caller checks (and finishes on the CPU from `x` if short).
pub fn pcg(m: &LowerCsc, full: &crate::linsolve::FullRows, b: &[f64], x: &mut [f64], tol: f64, max_iter: usize, budget_s: f64) -> Result<Outcome, String> {
    let g = gpu().ok_or("no GPU")?;
    let t0 = Instant::now();
    let n = m.n;
    let nnz = full.col.len();
    let cap = g.device.limits().max_storage_buffer_binding_size.min(g.device.limits().max_buffer_size);
    if (4 * nnz as u64) > cap || (4 * (n as u64 + 1)) > cap {
        return Err(format!("the matrix ({nnz} entries) is larger than the GPU's largest buffer"));
    }
    if n > u32::MAX as usize / 2 || nnz > u32::MAX as usize {
        return Err("too many unknowns for the GPU solve".into());
    }
    let groups = |count: usize| (count as u32).div_ceil(WG);
    if groups(n) > 65535 {
        return Err("too many unknowns for one GPU dispatch".into());
    }
    // the matrix (single precision) and the preconditioner, once
    let rowptr: Vec<u32> = full.ptr.iter().map(|&p| p as u32).collect();
    let val: Vec<f32> = full.val.iter().map(|&v| v as f32).collect();
    let minv: Vec<f32> = crate::linsolve::block_jacobi(m).iter().map(|&v| v as f32).collect();
    let dev = &g.device;
    let init = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage });
    let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let params = [n as u32, if m.bs == 3 { (n / 3) as u32 } else { 0 }, m.bs as u32, DOT_GROUPS];
    let pbuf = init("params", bytemuck::cast_slice(&params), wgpu::BufferUsages::UNIFORM);
    let rp = init("rowptr", bytemuck::cast_slice(&rowptr), st);
    let cb = init("col", bytemuck::cast_slice(&full.col), st);
    let vb = init("val", bytemuck::cast_slice(&val), st);
    let mb = init("minv", bytemuck::cast_slice(&minv), st);
    drop((rowptr, val, minv));
    let zeros = vec![0f32; n.max(1)];
    let xb = init("x", bytemuck::cast_slice(&zeros), st);
    let rb = init("r", bytemuck::cast_slice(&zeros), st);
    let zb = init("z", bytemuck::cast_slice(&zeros), st);
    let pb = init("p", bytemuck::cast_slice(&zeros), st);
    let qb = init("q", bytemuck::cast_slice(&zeros), st);
    let part = init("part", bytemuck::cast_slice(&vec![0f32; 2 * DOT_GROUPS as usize]), st);
    let sb = init("scalars", bytemuck::cast_slice(&[0f32; 8]), st);
    let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mechfaber-fem pcg"),
        layout: &g.layout,
        entries: &[&pbuf, &rp, &cb, &vb, &mb, &xb, &rb, &zb, &pb, &qb, &part, &sb]
            .iter()
            .enumerate()
            .map(|(i, buf)| wgpu::BindGroupEntry { binding: i as u32, resource: buf.as_entire_binding() })
            .collect::<Vec<_>>(),
    });
    let elem = groups(n);
    let pre = if m.bs == 3 { groups(n / 3) } else { elem };
    let dispatch = |enc: &mut wgpu::CommandEncoder, name: &str, count: u32| {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(name), timestamp_writes: None });
        pass.set_pipeline(g.pipe(name));
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(count.max(1), 1, 1);
    };

    let bnorm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
    let mut r = vec![0.0f64; n];
    let mut ax = vec![0.0f64; n];
    let (mut iterations, mut rounds, mut best) = (0usize, 0usize, f64::INFINITY);
    loop {
        // the true residual, in double precision
        full.mul(x, &mut ax);
        for i in 0..n {
            r[i] = b[i] - ax[i];
        }
        let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        let rel = rn / bnorm;
        let debug = std::env::var("MECHFABER_FEM_GPU_DEBUG").is_ok();
        if debug {
            eprintln!("gpu outer round {rounds}: relative residual {rel:e} after {iterations} iterations");
        }
        if rel <= tol || iterations >= max_iter || t0.elapsed().as_secs_f64() > budget_s || rounds >= 40 || !(rel < 0.9 * best) {
            return Ok(Outcome { iterations, rounds, residual: rel, device: g.name.clone() });
        }
        best = rel;
        rounds += 1;
        // A d = r / |r| on the device
        let scaled: Vec<f32> = r.iter().map(|v| (v / rn) as f32).collect();
        g.queue.write_buffer(&rb, 0, bytemuck::cast_slice(&scaled));
        g.queue.write_buffer(&xb, 0, bytemuck::cast_slice(&zeros));
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mechfaber-fem pcg start") });
        dispatch(&mut enc, "precond", pre);
        dispatch(&mut enc, "copy_zp", elem);
        dispatch(&mut enc, "dot_rz_rr", DOT_GROUPS);
        dispatch(&mut enc, "finish_beta", 1);
        g.queue.submit([enc.finish()]);
        let start_rr = g.read(&sb, 32)?.get(4).copied().unwrap_or(1.0) as f64;
        if debug {
            eprintln!("  start rr {start_rr:e} (expected 1 for the scaled residual)");
        }
        let mut inner = 0usize;
        let t_round = Instant::now();
        let (mut best_rr, mut best_at) = (start_rr, 0usize);
        loop {
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mechfaber-fem pcg batch") });
            for _ in 0..BATCH {
                dispatch(&mut enc, "spmv", elem);
                dispatch(&mut enc, "dot_pq", DOT_GROUPS);
                dispatch(&mut enc, "finish_alpha", 1);
                dispatch(&mut enc, "update_xr", elem);
                dispatch(&mut enc, "precond", pre);
                dispatch(&mut enc, "dot_rz_rr", DOT_GROUPS);
                dispatch(&mut enc, "finish_beta", 1);
                dispatch(&mut enc, "update_p", elem);
            }
            g.queue.submit([enc.finish()]);
            inner += BATCH;
            let sv = g.read(&sb, 32)?;
            let rr = sv.get(4).copied().unwrap_or(0.0) as f64;
            if debug && inner <= 64 || debug && inner % 512 == 0 {
                eprintln!("  inner {inner}: rr/rr0 {:e} scalars {:?}", rr / start_rr, &sv[..5]);
            }
            if !rr.is_finite() {
                return Err("the GPU solve diverged".into());
            }
            if rr < 0.81 * best_rr {
                best_rr = rr;
                best_at = inner;
            }
            let stalled = inner - best_at >= STALL_WINDOW;
            if rr <= INNER_TOL * INNER_TOL * start_rr || stalled || iterations + inner >= max_iter || t0.elapsed().as_secs_f64() > budget_s {
                break;
            }
        }
        iterations += inner;
        if debug {
            eprintln!("  round {rounds}: {inner} GPU iterations in {:.3} s ({:.3} ms each, {n} unknowns, {nnz} entries)", t_round.elapsed().as_secs_f64(), 1e3 * t_round.elapsed().as_secs_f64() / inner.max(1) as f64);
        }
        let d = g.read(&xb, 4 * n as u64)?;
        for i in 0..n {
            x[i] += rn * d[i] as f64;
        }
    }
}
