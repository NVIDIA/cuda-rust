/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Kernels with direct control over Tile IR instructions, layout and scheduling.
//! This collection includes experimental schedules and entries using raw pointers
//! or unchecked accesses. Kernels that write through pointers obtained from
//! shared references belong here. See [`gemm_split_k`], [`qkv`] and [`nvfp4_moe`].

pub mod argmax;
pub mod attention;
pub mod attention_f16;
pub mod attention_scheduled;
pub mod fused_transformer;
pub mod gemm;
pub mod gemm_narrow_nt;
pub mod gemm_split_k;
pub mod gemm_variants;
pub mod kv_cache;
pub mod kvbm;
pub mod moe;
pub mod moe_f16;
pub mod norms;
pub mod norms_decode;
pub mod nvfp4_moe;
pub mod positional;
pub mod qkv;
