/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Compare fixed split counts and tune FP16 A[M,2048] @ B[128,2048].T.
//! Run from cutile-rs: cargo run --release -p cutile-examples --example gemm_split_k -- 1 17 289 952 8828

#[path = "gemm_split_k/schedule.rs"]
mod schedule;

use cuda_async::cuda_graph::CudaGraph;
use cuda_async::device_operation::DeviceOp;
use cuda_core::{Context, Stream};
use cutile::api::{full, randn_f16, zeros};
use cutile::bench::{do_bench, BenchOptions};
use cutile::error::{tensor_error, Error};
use cutile::half::f16;
use cutile::tensor::{Tensor, ToHostVec};
use schedule::{Schedule, FAMILIES, SPLITS};
use std::{collections::BTreeMap, sync::Arc, time::Duration};

const N: i32 = 128;
const K: i32 = 2048;
const COPIES: usize = 16;
const CONFIRM_ROUNDS: usize = 12;

struct Problem {
    rows: i32,
    a: Arc<Tensor<f16>>,
    b: Arc<Tensor<f16>>,
    output: Arc<Tensor<f16>>,
    partials: Tensor<f32>,
    reference: Vec<f16>,
    stream: Arc<Stream>,
}

impl Problem {
    fn new(rows: i32, stream: &Arc<Stream>) -> Result<Self, Error> {
        let m = rows as usize;
        let a =
            Arc::new(randn_f16(f16::ZERO, f16::ONE, [m, K as usize], Some(17)).sync_on(stream)?);
        let b = Arc::new(
            randn_f16(f16::ZERO, f16::ONE, [N as usize, K as usize], Some(29)).sync_on(stream)?,
        );
        let reference = reference(
            &(&a).to_host_vec().sync_on(stream)?,
            &(&b).to_host_vec().sync_on(stream)?,
        );
        // Kernels see exactly M rows. A trailing guard row catches output over-writes.
        let output = Arc::new(full(f16::NAN, &[m + 1, N as usize]).sync_on(stream)?);
        let partials = zeros::<f32>(&[8 * m * N as usize]).sync_on(stream)?;
        Ok(Self {
            rows,
            a,
            b,
            output,
            partials,
            reference,
            stream: stream.clone(),
        })
    }

    fn poison(&self, schedule: Schedule) -> Result<(), Error> {
        // SAFETY: both ranges belong to this problem and are reused only on its stream.
        unsafe {
            cuda_core::memset_d8_async(
                self.output.device_pointer().cu_deviceptr(),
                0xff,
                (self.rows as usize + 1) * N as usize * size_of::<f16>(),
                &self.stream,
            )?;
            if schedule.parts() > 1 {
                cuda_core::memset_d8_async(
                    self.partials.device_pointer().cu_deviceptr(),
                    0xff,
                    schedule.parts() as usize * self.reference.len() * size_of::<f32>(),
                    &self.stream,
                )?;
            }
        }
        Ok(())
    }

    fn check(&self) -> Result<(), Error> {
        let values = (&self.output).to_host_vec().sync_on(&self.stream)?;
        for (i, (&actual, &expected)) in values.iter().zip(&self.reference).enumerate() {
            let (actual, expected) = (actual.to_f32(), expected.to_f32());
            // Different FP32 summation orders can round to neighboring FP16 values.
            if !actual.is_finite() || (actual - expected).abs() > 0.015 + 0.002 * expected.abs() {
                return Err(tensor_error(&format!(
                    "C[{},{}] is {actual}, expected {expected}",
                    i / N as usize,
                    i % N as usize
                )));
            }
        }
        if values[self.reference.len()..]
            .iter()
            .any(|x| x.to_bits() != u16::MAX)
        {
            return Err(tensor_error("GEMM wrote past the last output row"));
        }
        Ok(())
    }

    fn prepare(&self, schedule: Schedule, copies: usize) -> Result<Variant<'_>, Error> {
        // Compile before capture and check both the eager and captured sequences.
        self.poison(schedule)?;
        schedule.launch(self, None)?;
        self.check()?;
        let graph = CudaGraph::scope(&self.stream, |scope| {
            for _ in 0..copies {
                schedule.launch(self, Some(scope))?;
            }
            Ok(())
        })?;
        self.poison(schedule)?;
        graph.launch().sync_on(&self.stream)?;
        self.check()?;
        Ok(Variant {
            schedule,
            graph,
            problem: self,
        })
    }
}

impl Drop for Problem {
    fn drop(&mut self) {
        // A replay can still be in flight on an error path. The raw-pointer
        // launches borrow all four allocations until the stream drains.
        let _ = self.stream.synchronize();
    }
}

fn reference(a: &[f16], b: &[f16]) -> Vec<f16> {
    // Transpose B once so each FP32 product updates contiguous output columns.
    // Each dot accumulates in increasing K order and rounds to FP16 only once.
    let mut weights = vec![[0.0f32; N as usize]; K as usize];
    for (n, row) in b.as_chunks::<{ K as usize }>().0.iter().enumerate() {
        for (panel, &w) in weights.iter_mut().zip(row) {
            panel[n] = w.to_f32();
        }
    }
    let mut output = Vec::with_capacity(a.len() / K as usize * N as usize);
    for row in a.as_chunks::<{ K as usize }>().0 {
        let mut sums = [0.0f32; N as usize];
        for (&x, panel) in row.iter().zip(&weights) {
            let x = x.to_f32();
            for (sum, w) in sums.iter_mut().zip(panel) {
                *sum += x * w;
            }
        }
        output.extend(sums.map(f16::from_f32));
    }
    output
}

struct Variant<'a> {
    schedule: Schedule,
    graph: CudaGraph<()>,
    problem: &'a Problem,
}

impl Variant<'_> {
    fn replay(&self) -> Result<(), Error> {
        // SAFETY: the graph only uses this problem's live buffers on this stream.
        unsafe {
            self.graph.launch().async_on(&self.problem.stream)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Timing {
    q1: f32,
    median: f32,
    q3: f32,
}

fn confirm(finalists: &[Variant<'_>], stream: &Arc<Stream>) -> Result<Vec<Timing>, Error> {
    let start = stream.context().new_event()?;
    let stop = stream.context().new_event()?;
    let mut samples = vec![Vec::with_capacity(CONFIRM_ROUNDS); finalists.len()];
    // Reverse the entire order on alternate rounds. Every finalist gets first
    // and last positions (or symmetric interior positions) on the same buffers.
    for round in 0..CONFIRM_ROUNDS {
        for position in 0..finalists.len() {
            let i = if round % 2 == 0 {
                position
            } else {
                finalists.len() - 1 - position
            };
            start.record(stream)?;
            finalists[i].replay()?;
            stop.record(stream)?;
            stop.synchronize()?;
            samples[i].push(start.elapsed_time(&stop)? * 1000.0 / COPIES as f32);
        }
    }
    Ok(samples
        .into_iter()
        .map(|mut times| {
            times.sort_by(f32::total_cmp);
            let n = times.len();
            Timing {
                q1: times[n / 4],
                median: (times[n / 2 - 1] + times[n / 2]) / 2.0,
                q3: times[3 * n / 4],
            }
        })
        .collect())
}

struct Row {
    m: i32,
    fixed: [f32; 4],
    families: BTreeMap<&'static str, (Schedule, Timing)>,
}

fn run(
    m: i32,
    stream: &Arc<Stream>,
    clusters: bool,
    check_only: bool,
    all_dots: bool,
) -> Result<Option<Row>, Box<dyn std::error::Error>> {
    let problem = Problem::new(m, stream)?;
    let opts = BenchOptions {
        clear_l2: false,
        warmup: Duration::from_micros(100),
        rep: Duration::from_millis(2),
        min_reps: 5,
        max_reps: 15,
    };
    let fixed = SPLITS.map(Schedule::fixed);
    let mut screened = Vec::new();
    let mut best = BTreeMap::<&str, (f32, Schedule)>::new();
    let mut checked = 0;
    for schedule in Schedule::candidates(m, clusters, all_dots) {
        let variant = problem
            .prepare(schedule, if check_only { 1 } else { COPIES })
            .map_err(|err| format!("M={m}, {schedule:?}: {err}"))?;
        checked += 1;
        if check_only {
            continue;
        }
        let median = do_bench(stream, &opts, |_| variant.replay())?.median_ms();
        let prior = best.entry(schedule.family()).or_insert((median, schedule));
        if median < prior.0 {
            *prior = (median, schedule);
        }
        screened.push(variant);
    }
    if check_only {
        println!(
            "M={m} passed {checked} schedules (eager and graph, every output and the guard row)"
        );
        return Ok(None);
    }
    let finalists: Vec<_> = screened
        .into_iter()
        .filter(|v| fixed.contains(&v.schedule) || best[v.schedule.family()].1 == v.schedule)
        .collect();
    let times = confirm(&finalists, stream)?;
    let mut fixed_us = [0.0; 4];
    let mut families = BTreeMap::new();
    for (variant, timing) in finalists.iter().zip(times) {
        let schedule = variant.schedule;
        if let Some(i) = fixed.iter().position(|&s| s == schedule) {
            fixed_us[i] = timing.median;
        }
        // The fixed controls have also been confirmed. Keep one if it beat
        // the screened finalist from the same family in this fresh comparison.
        let entry = families
            .entry(schedule.family())
            .or_insert((schedule, timing));
        if timing.median < entry.1.median {
            *entry = (schedule, timing);
        }
    }
    Ok(Some(Row {
        m,
        fixed: fixed_us,
        families,
    }))
}

fn print_tables(rows: &[Row]) {
    println!("Warm CUDA graph timing in µs/GEMM ({COPIES} complete GEMMs/replay, {CONFIRM_ROUNDS} alternating rounds, same stream and buffers)");
    println!("Fixed 32x16x128 MMA, one group, load latency 3. Parts 2, 4 and 8 include the FP32 reduction launch.");
    println!("M       parts=1  parts=2  parts=4  parts=8");
    for row in rows {
        print!("{:<6}", row.m);
        for t in row.fixed {
            print!(" {t:>8.3}");
        }
        println!();
    }
    println!("Tuned family medians in µs/GEMM. Brackets give the interquartile range of the fastest observed schedule.");
    print!("M     ");
    for family in FAMILIES {
        print!(" {family:>9}");
    }
    println!("   winner [p25,p75] and launch parameters");
    for row in rows {
        print!("{:<6}", row.m);
        for family in FAMILIES {
            if let Some((_, t)) = row.families.get(family) {
                print!(" {:>9.3}", t.median);
            } else {
                print!(" {:>9}", "-");
            }
        }
        let (family, (schedule, t)) = row
            .families
            .iter()
            .min_by(|(_, (_, a)), (_, (_, b))| a.median.total_cmp(&b.median))
            .unwrap();
        println!("   {family} [{:.3},{:.3}] {schedule:?}", t.q1, t.q3);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut check_only = false;
    let mut all_dots = false;
    let mut heights = Vec::new();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("gemm_split_k [--check-only] [--all-dots] [M ...]");
                return Ok(());
            }
            "--check-only" => check_only = true,
            "--all-dots" => all_dots = true,
            _ => heights.push(arg.parse::<i32>()?),
        }
    }
    if heights.is_empty() {
        heights = vec![1, 17, 289, 952, 8828];
    }
    if heights.iter().any(|&m| {
        m <= 0
            || m.checked_mul(K).is_none()
            || m.checked_mul(8 * N).is_none()
            || (m as u32).div_ceil(8) > 65_535
    }) {
        return Err(
            "M must be positive and fit the 32-bit offsets and CUDA grid (maximum 524280)".into(),
        );
    }
    if !cutile_examples::requirements::INBOUNDS.check("gemm_split_k", 0)? {
        return Ok(());
    }
    let ctx = Context::new(0)?;
    let stream = ctx.new_stream()?;
    let clusters = ctx.supports_cluster_launch()?;
    println!(
        "{} — FP16 [M, {K}] @ [{N}, {K}].T with FP32 accumulation",
        ctx.device_name()?
    );
    let mut rows = Vec::new();
    for m in heights {
        if let Some(result) = run(m, &stream, clusters, check_only, all_dots)? {
            rows.push(result);
        }
    }
    if !check_only {
        print_tables(&rows);
    }
    Ok(())
}
