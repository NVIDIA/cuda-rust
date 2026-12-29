/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Candidate launches for contiguous FP16 A[M,K], B[N,K] and C[M,N].
use super::{Problem, K, N};
use cuda_async::cuda_graph::Scope;
use cuda_async::device_operation::GraphNode;
use cuda_async::error::DeviceError;
use cuda_core::Stream;
use cutile::tile_kernel::{CompileOptions, TileKernel};
use cutile_kernels::tileir::gemm_narrow_nt::kernels::{batched, resident, row_dots, stagger};
use cutile_kernels::tileir::gemm_split_k::kernels::{finish, gemm_nt};
use std::sync::Arc;

pub(super) const FAMILIES: [&str; 6] = ["dots", "full", "grouped", "split", "resident", "wide"];
pub(super) const SPLITS: [i32; 4] = [1, 2, 4, 8];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Dots {
        bm: i32,
        bn: i32,
    },
    // With multiple groups, BK is the width of one group; otherwise it is the loop step.
    Mma {
        bm: i32,
        bn: i32,
        bk: i32,
        groups: i32,
        parts: i32,
        latency: i32,
        b_load: i32,
        order: i32,
    },
    Grouped {
        bm: i32,
        bn: i32,
        bk: i32,
        groups: i32,
        transpose: bool,
        occupancy: i32,
    },
    Resident {
        columns_first: bool,
    },
    Wide {
        bm: i32,
        bk: i32,
        rotation: i32,
        load_a: i32,
        load_b: i32,
        ctas: i32,
        occupancy: i32,
        rank3_a: bool,
    },
}

impl Schedule {
    pub(super) fn fixed(parts: i32) -> Self {
        Self::Mma {
            bm: 32,
            bn: 16,
            bk: 128,
            groups: 1,
            parts,
            latency: 3,
            b_load: 1,
            order: 0,
        }
    }

    pub(super) fn family(self) -> &'static str {
        match self {
            Self::Dots { .. } => "dots",
            Self::Mma { parts, .. } if parts > 1 => "split",
            Self::Mma { groups: 1, .. } => "full",
            Self::Mma { .. } | Self::Grouped { .. } => "grouped",
            Self::Resident { .. } => "resident",
            Self::Wide { .. } => "wide",
        }
    }

    pub(super) fn candidates(rows: i32, clusters: bool, all_dots: bool) -> Vec<Self> {
        let mut candidates = SPLITS.map(Self::fixed).to_vec();
        // Each dot block reads the full K. Screen it while M is small enough
        // that the extra reads of B are a plausible trade for more parallelism.
        if all_dots || rows <= 128 {
            for (bm, bn) in [(1, 1), (1, 2), (2, 2), (1, 4)] {
                if rows % bm == 0 && rows / bm <= i32::from(u16::MAX) {
                    candidates.push(Self::Dots { bm, bn });
                }
            }
        }
        // Vary the output tile as well as the number of K partitions. A wider
        // tile reuses more input per block, while splitting K can fill a grid
        // with too few output tiles. Keep the four fixed controls separate.
        for (bm, bn, bk, parts, latency, order) in [
            (16, 16, 64, 1, 3, 0),
            (32, 32, 128, 1, 6, 0),
            (64, 32, 128, 1, 3, 2),
            (64, 64, 64, 1, 3, 2),
            (32, 32, 64, 8, 3, 0),
            (32, 32, 64, 4, 3, 0),
            (32, 32, 128, 4, 3, 0),
            (64, 32, 64, 4, 3, 0),
            (32, 64, 128, 4, 3, 0),
        ] {
            candidates.push(Self::Mma {
                bm,
                bn,
                bk,
                groups: 1,
                parts,
                latency,
                b_load: 1,
                order,
            });
        }
        // Pack the K groups into a single batched MMA; small M/N tiles pad
        // the MMA operands and crop the accumulator. Try a permuted B load.
        for (bm, bn, groups, latency, b_load, order) in [
            (8, 4, 8, 3, 2, 0),
            (8, 4, 8, 6, 2, 0),
            (8, 4, 8, 10, 2, 1),
            (8, 4, 8, 6, 2, 1),
            (8, 8, 8, 6, 2, 1),
            (16, 8, 4, 6, 2, 2),
            (16, 16, 8, 10, 1, 0),
        ] {
            candidates.push(Self::Mma {
                bm,
                bn,
                bk: K / groups,
                groups,
                parts: 1,
                latency,
                b_load,
                order,
            });
        }
        // Loop over panels within each group using rank-three views of both inputs.
        for (bm, bn, bk, groups, transpose, occupancy) in [
            (8, 16, 64, 8, true, 2),
            (16, 32, 64, 4, false, 0),
            (16, 16, 32, 4, false, 0),
        ] {
            candidates.push(Self::Grouped {
                bm,
                bn,
                bk,
                groups,
                transpose,
                occupancy,
            });
        }
        for parts in [2, 4, 8] {
            for (bm, bn, groups, b_load, order) in [(8, 8, 4, 2, 1), (16, 16, 4, 1, 0)] {
                candidates.push(Self::Mma {
                    bm,
                    bn,
                    bk: K / (parts * groups),
                    groups,
                    parts,
                    latency: 6,
                    b_load,
                    order,
                });
            }
        }
        for columns_first in [false, true] {
            candidates.push(Self::Resident { columns_first });
        }
        // Always include a single-CTA wide tile. Cluster sizes, K-panel
        // rotation and load hints also affect which wave of blocks finishes last.
        for (bm, bk, rotation, load_a, load_b, ctas, occupancy, rank3_a) in [
            (64, 64, 0, 3, 3, 1, 0, false),
            (128, 128, 1, 6, 6, 1, 0, false),
            (128, 128, 11, 10, 10, 2, 0, true),
            (256, 64, 5, 10, 10, 2, 0, false),
            (256, 128, 1, 6, 6, 2, 1, false),
            (256, 128, 5, 6, 6, 2, 1, false),
            (512, 128, 1, 6, 6, 4, 1, false),
            (512, 128, 5, 6, 4, 4, 1, false),
        ] {
            if ctas == 1 || clusters {
                candidates.push(Self::Wide {
                    bm,
                    bk,
                    rotation,
                    load_a,
                    load_b,
                    ctas,
                    occupancy,
                    rank3_a,
                });
            }
        }
        candidates
    }

    pub(super) fn parts(self) -> i32 {
        match self {
            Self::Mma { parts, .. } => parts,
            _ => 1,
        }
    }

    pub(super) fn launch(
        self,
        problem: &Problem,
        capture: Option<&Scope>,
    ) -> Result<(), DeviceError> {
        let rows = problem.rows;
        let a = problem.a.device_pointer();
        let b = problem.b.device_pointer();
        let c = problem.output.device_pointer();
        let stream = &problem.stream;
        // SAFETY: Problem owns the distinct, contiguous A, B, C and FP32 scratch
        // for every eager launch and graph replay, all on this stream. Candidate
        // construction enforces divisibility for unmasked accesses and the
        // launch grids below cover every output tile, including ragged M.
        match self {
            Self::Dots { bm, bn } => {
                let kernel = unsafe { row_dots(a, b, c) }
                    .generics(args([rows, N, K, bm, bn, K / 32]))
                    .grid((1, (N / bn) as u32, (rows / bm) as u32));
                submit(kernel, stream, capture)
            }
            Self::Mma {
                bm,
                bn,
                bk,
                groups,
                parts,
                latency,
                b_load,
                order,
            } => {
                let partials = problem.partials.device_pointer();
                let mt = (rows as u32).div_ceil(bm as u32);
                let nt = (N / bn) as u32;
                let grid = match order {
                    1 => (parts as u32, nt, mt),
                    2 => (mt, nt, 1), // Single K partition only.
                    _ => (parts as u32, mt, nt),
                };
                let kernel = unsafe { gemm_nt(a, b, c, partials) }
                    .generics(args([
                        N,
                        K,
                        bm,
                        bn,
                        K / parts,
                        groups,
                        bk,
                        latency,
                        b_load,
                        order,
                        rows,
                        parts,
                        rows * N,
                    ]))
                    .grid(grid);
                submit(kernel, stream, capture)?;
                if parts > 1 {
                    let reduce = unsafe { finish(partials, c) }
                        .generics(args([N, 8, 32, parts, rows, rows * N]))
                        .grid((1, (rows as u32).div_ceil(8), (N / 32) as u32));
                    submit(reduce, stream, capture)?;
                }
                Ok(())
            }
            Self::Grouped {
                bm,
                bn,
                bk,
                groups,
                transpose,
                occupancy,
            } => {
                let inner = K / groups;
                let mt = (rows as u32).div_ceil(bm as u32);
                let nt = (N / bn) as u32;
                let (om, on, grid) = if transpose {
                    (bn, bm, (1, nt, mt))
                } else {
                    (bm, bn, (1, mt, nt))
                };
                // INNER specializes the tile extent. Pass the same value as
                // an ordinary launch argument for the group stride of A and B.
                let kernel = unsafe { batched(a, b, c, inner) }
                    .generics(args([
                        rows,
                        N,
                        K,
                        bm,
                        bn,
                        groups,
                        inner,
                        bk,
                        i32::from(transpose),
                        om,
                        on,
                    ]))
                    .grid(grid)
                    .compile_options(options(1, occupancy));
                submit(kernel, stream, capture)
            }
            Self::Resident { columns_first } => {
                let mt = (rows as u32).div_ceil(64);
                let grid = if columns_first {
                    (1, 8, mt)
                } else {
                    (1, mt, 8)
                };
                let kernel = unsafe { resident(a, b, c) }
                    .generics(args([rows, i32::from(columns_first)]))
                    .grid(grid);
                submit(kernel, stream, capture)
            }
            Self::Wide {
                bm,
                bk,
                rotation,
                load_a,
                load_b,
                ctas,
                occupancy,
                rank3_a,
            } => {
                let kernel = unsafe { stagger(a, b, c) }
                    .generics(args([
                        rows,
                        N,
                        K,
                        bm,
                        bk,
                        rotation,
                        load_a,
                        load_b,
                        K / 64,
                        i32::from(rank3_a),
                    ]))
                    .grid(((rows as u32).div_ceil(bm as u32), 1, 1))
                    .compile_options(options(ctas, occupancy));
                submit(kernel, stream, capture)
            }
        }
    }
}

fn args<const LEN: usize>(values: [i32; LEN]) -> Vec<String> {
    values.map(|v| v.to_string()).into()
}

fn options(ctas: i32, occupancy: i32) -> CompileOptions {
    let mut options = CompileOptions::default();
    if ctas > 1 {
        options = options.num_cta_in_cga(ctas);
    }
    if occupancy > 0 {
        options = options.occupancy(occupancy);
    }
    options
}

fn submit(
    op: impl GraphNode,
    stream: &Arc<Stream>,
    capture: Option<&Scope>,
) -> Result<(), DeviceError> {
    if let Some(scope) = capture {
        scope.record(op)?;
    } else {
        op.sync_on(stream)?;
    }
    Ok(())
}
