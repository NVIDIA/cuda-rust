/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * CUDA graphs example — scoped capture with borrowed buffers.
 *
 * Demonstrates scope(...).graph(stream), which captures a CUDA graph
 * using an imperative closure. Each s.record(op) records immediately,
 * releasing borrows — so the same buffer can be written by one kernel
 * and read by the next.
 *
 * No Arc, no try_partition, no take_output, no SharedDeviceOp.
 *
 * Usage:
 *   cargo run -p cutile-examples --example cuda_graphs
 */

use cuda_core::{Context, Stream};
use cutile::error::Error;
use cutile::prelude::*;
use std::time::Instant;

use cutile_kernels::cutile::linalg::kernels::matvec;
use cutile_kernels::cutile::pointwise::vector_ops::add;
use cutile_kernels::cutile::rowwise::kernels::rms_norm;

// ═══════════════════════════════════════════════════════════════════════════════
// Model
// ═══════════════════════════════════════════════════════════════════════════════

struct Config {
    d: usize,
    n_layers: usize,
    block: usize,
    bn: usize,
    bk: usize,
    eps: f32,
}

impl Config {
    fn rms_generics(&self) -> Vec<String> {
        vec!["1".into(), self.d.to_string(), self.d.to_string()]
    }
    fn mv_generics(&self) -> Vec<String> {
        vec![self.bn.to_string(), self.bk.to_string(), self.d.to_string()]
    }
}

struct LayerWeights {
    norm_w: Tensor<f32>,
    wq: Tensor<f32>,
    wo: Tensor<f32>,
}

/// Pre-allocated per-layer buffers. Plain Tensors — no Arc needed.
struct LayerBuffers {
    norm: Tensor<f32>,     // (1, d)
    q: Tensor<f32>,        // (d,)
    o: Tensor<f32>,        // (d,)
    residual: Tensor<f32>, // (d,)
}

impl LayerBuffers {
    fn allocate(d: usize, stream: &Arc<Stream>) -> Result<Self, Error> {
        Ok(Self {
            norm: api::zeros(&[1, d]).sync_on(stream)?,
            q: api::zeros(&[d]).sync_on(stream)?,
            o: api::zeros(&[d]).sync_on(stream)?,
            residual: api::zeros(&[d]).sync_on(stream)?,
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Graph model — scoped capture
// ═══════════════════════════════════════════════════════════════════════════════

struct GraphModel {
    graph: CudaGraph<()>,
    input: Tensor<f32>, // (d,) — copy new embedding here before launch
    buffers: Vec<LayerBuffers>,
}

impl GraphModel {
    fn new(cfg: &Config, weights: &[LayerWeights], stream: &Arc<Stream>) -> Result<Self, Error> {
        let mut input: Tensor<f32> = api::ones::<f32>(&[cfg.d]).sync_on(stream)?;
        let mut buffers: Vec<_> = (0..cfg.n_layers)
            .map(|_| LayerBuffers::allocate(cfg.d, stream))
            .collect::<Result<_, _>>()?;
        stream.synchronize()?;

        // Capture the forward pass as a CUDA graph. Each s.record()
        // records a graph node, releasing borrows between kernels.
        let graph = CudaGraph::scope(stream, |s| {
            for (w, bufs) in weights.iter().zip(buffers.iter_mut()) {
                // Create a (1,d) view of input for rms_norm. The view borrows
                // input — after record consumes the op, the borrow is released.
                let hidden_2d = input.view(&[1, cfg.d])?;

                // RMSNorm: hidden(1,d) → norm(1,d)
                s.record(
                    rms_norm(
                        (&mut bufs.norm).partition([1, cfg.d]),
                        &hidden_2d,
                        &w.norm_w,
                        cfg.eps,
                    )
                    .generics(cfg.rms_generics()),
                )?;
                // hidden_2d dropped — input no longer borrowed.

                // Q projection: norm(1,d) @ wq^T → q(d,)
                s.record(
                    matvec((&mut bufs.q).partition([cfg.bn]), &bufs.norm, &w.wq)
                        .generics(cfg.mv_generics()),
                )?;

                // O projection: q(1,d) @ wo^T → o(d,)
                let q_2d = bufs.q.view(&[1, cfg.d])?;
                s.record(
                    matvec((&mut bufs.o).partition([cfg.bn]), &q_2d, &w.wo)
                        .generics(cfg.mv_generics()),
                )?;

                // Residual: hidden(d,) + o(d,) → residual(d,)
                s.record(add(
                    (&mut bufs.residual).partition([cfg.block]),
                    &input,
                    &bufs.o,
                ))?;

                // Copy residual into input for the next layer.
                s.record(api::memcpy(&mut input, &bufs.residual))?;
            }
            Ok(())
        })?;

        Ok(Self {
            graph,
            input,
            buffers,
        })
    }

    fn output(&self) -> &Tensor<f32> {
        &self.buffers.last().unwrap().residual
    }

    fn forward(&mut self, embedding: &Tensor<f32>) -> Result<(), DeviceError> {
        self.graph.update(api::memcpy(&mut self.input, embedding))?;
        self.graph.launch().sync_on(self.graph.stream())?;
        Ok(())
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Eager forward — same kernels, no graph, for validation
// ═══════════════════════════════════════════════════════════════════════════════

fn eager_forward(
    cfg: &Config,
    weights: &[LayerWeights],
    input: &Tensor<f32>,
    stream: &Arc<Stream>,
) -> Result<Vec<f32>, Error> {
    let mut buffers: Vec<_> = (0..cfg.n_layers)
        .map(|_| LayerBuffers::allocate(cfg.d, stream))
        .collect::<Result<_, _>>()?;

    let mut input_buf = input.dup().sync_on(stream)?;

    for (w, bufs) in weights.iter().zip(buffers.iter_mut()) {
        let hidden_2d = input_buf.view(&[1, cfg.d])?;
        rms_norm(
            (&mut bufs.norm).partition([1, cfg.d]),
            &hidden_2d,
            &w.norm_w,
            cfg.eps,
        )
        .generics(cfg.rms_generics())
        .sync_on(stream)?;

        matvec((&mut bufs.q).partition([cfg.bn]), &bufs.norm, &w.wq)
            .generics(cfg.mv_generics())
            .sync_on(stream)?;

        let q_2d = bufs.q.view(&[1, cfg.d])?;
        matvec((&mut bufs.o).partition([cfg.bn]), &q_2d, &w.wo)
            .generics(cfg.mv_generics())
            .sync_on(stream)?;

        add(
            (&mut bufs.residual).partition([cfg.block]),
            &input_buf,
            &bufs.o,
        )
        .sync_on(stream)?;

        api::memcpy(&mut input_buf, &bufs.residual).sync_on(stream)?;
    }

    let host: Vec<f32> = buffers
        .last()
        .unwrap()
        .residual
        .dup()
        .to_host_vec()
        .sync_on(stream)?;
    Ok(host)
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════════════

fn main() -> Result<(), Error> {
    if !cutile_examples::requirements::BASELINE.check("cuda_graphs", 0)? {
        return Ok(());
    }

    let device = Context::new(0)?;
    let stream = device.new_stream()?;

    let bk = if device.compute_capability()? == (10, 0) {
        512
    } else {
        64
    };
    let cfg = Config {
        d: 2048,
        n_layers: 22,
        block: 128,
        bn: 2,
        bk,
        eps: 1e-5,
    };

    println!("Allocating model: d={}, layers={}", cfg.d, cfg.n_layers);

    // Deterministic weights for validation.
    let weights: Vec<LayerWeights> = (0..cfg.n_layers)
        .map(|_| {
            Ok(LayerWeights {
                norm_w: api::ones::<f32>(&[cfg.d]).sync_on(&stream)?,
                wq: api::ones::<f32>(&[cfg.d, cfg.d]).sync_on(&stream)?,
                wo: api::ones::<f32>(&[cfg.d, cfg.d]).sync_on(&stream)?,
            })
        })
        .collect::<Result<_, Error>>()?;

    let mut model = GraphModel::new(&cfg, &weights, &stream)?;
    println!("Graph captured.");

    // ── Validation ──────────────────────────────────────────────────────────

    let test_input = api::ones::<f32>(&[cfg.d]).sync_on(&stream)?;

    // Reuse the same projection buffers across two replays.
    for _ in 0..2 {
        model.forward(&test_input)?;
    }
    let graph_output: Vec<f32> = model
        .output()
        .dup()
        .to_host_vec()
        .sync_on(model.graph.stream())?;

    // Eager path.
    let eager_output = eager_forward(&cfg, &weights, &test_input, &stream)?;

    assert!(graph_output
        .iter()
        .chain(&eager_output)
        .all(|x| x.is_finite()));
    let max_diff = graph_output
        .iter()
        .zip(eager_output.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    println!("Validation: max abs diff = {max_diff:.2e}");
    assert!(
        max_diff < 1e-2,
        "Graph output diverged from eager: max_diff={max_diff}"
    );
    println!("Validation passed.");

    // ── Timing ──────────────────────────────────────────────────────────────

    let n_tokens = 32;
    let start = Instant::now();
    for _ in 0..n_tokens {
        model.forward(&test_input)?;
    }
    let elapsed = start.elapsed();
    let tps = n_tokens as f64 / elapsed.as_secs_f64();
    println!(
        "{n_tokens} tokens in {:.2}s = {tps:.1} tok/s",
        elapsed.as_secs_f64()
    );

    Ok(())
}
