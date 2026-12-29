/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Kernels with safe launchers. Inputs are borrowed for reading, and writes go
//! through exclusive output tensors or partitions. Start with [`linalg`] for
//! GEMM, [`attention_f32`] for grouped-query attention, or [`rowwise`] for
//! reductions.

pub mod argmax;
pub mod attention_f32;
pub mod embeddings;
pub mod kv_cache;
pub mod linalg;
pub mod pointwise;
pub mod positional;
pub mod rowwise;
