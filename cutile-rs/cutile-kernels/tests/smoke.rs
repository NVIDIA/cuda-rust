/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use cutile::compile_api::KernelCompiler;
use cutile_compiler::ast::Module;
use cutile_ir::bytecode::BytecodeVersion;

const TEST_STACK_SIZE: usize = 32_000_000;
const TARGET: &str = "sm_120";

type ModuleAst = fn() -> Module;

struct SmokeCase {
    name: &'static str,
    module_ast: ModuleAst,
    module_name: &'static str,
    function_name: &'static str,
    generics: Vec<String>,
    strides: Vec<(&'static str, Vec<i32>)>,
    grid: Option<(u32, u32, u32)>,
}

fn g(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_string()).collect()
}

fn compile_cases(cases: Vec<SmokeCase>) {
    compile_cases_for_target(cases, TARGET, None);
}

fn compile_cases_for_target(
    cases: Vec<SmokeCase>,
    target: &'static str,
    version: Option<BytecodeVersion>,
) {
    std::thread::Builder::new()
        .stack_size(TEST_STACK_SIZE)
        .spawn(move || {
            for case in cases {
                eprintln!("smoke compiling {}", case.name);
                let stride_refs: Vec<(&str, &[i32])> = case
                    .strides
                    .iter()
                    .map(|(name, strides)| (*name, strides.as_slice()))
                    .collect();
                let mut compiler =
                    KernelCompiler::new(case.module_ast, case.module_name, case.function_name)
                        .target(target)
                        .generics(case.generics)
                        .strides(&stride_refs);
                if let Some(version) = version {
                    compiler = compiler.bytecode_version(version);
                }
                if let Some(grid) = case.grid {
                    compiler = compiler.grid(grid);
                }
                let artifacts = compiler
                    .compile()
                    .unwrap_or_else(|err| panic!("{} failed to compile: {err}", case.name));
                let ir = artifacts.ir_text();
                assert!(!ir.trim().is_empty(), "{} emitted empty IR", case.name);
                let bytecode = artifacts.bytecode().unwrap_or_else(|err| {
                    panic!("{} bytecode serialization failed: {err}", case.name)
                });
                assert!(!bytecode.is_empty(), "{} emitted empty bytecode", case.name);
                assert_eq!(
                    &bytecode[..8],
                    &[0x7F, b'T', b'i', b'l', b'e', b'I', b'R', 0x00],
                    "{} emitted invalid TileIR bytecode magic",
                    case.name
                );
            }
        })
        .expect("spawn smoke test thread")
        .join()
        .expect("smoke test thread panicked");
}

#[test]
fn smoke_compile_fused_qkv() {
    for (target, version) in [
        ("sm_90", BytecodeVersion::V13_3),
        ("sm_100", BytecodeVersion::V13_2),
        ("sm_120", BytecodeVersion::V13_2),
        ("sm_100", BytecodeVersion::V13_5),
    ] {
        compile_cases_for_target(
            vec![SmokeCase {
                name: "fused_qkv",
                module_ast: cutile_kernels::experimental::qkv::kernels::__module_ast_self,
                module_name: "kernels",
                function_name: "fused_qkv",
                generics: g(&["64", "64", "8"]),
                strides: vec![
                    ("x", vec![96, 1]),
                    ("w", vec![96, 1]),
                    ("gamma_q", vec![1]),
                    ("gamma_k", vec![1]),
                    ("slots", vec![1]),
                    ("q", vec![512, 1]),
                    ("k_cache", vec![256, 1]),
                    ("v_cache", vec![256, 1]),
                ],
                grid: Some((2, 1, 1)),
            }],
            target,
            Some(version),
        );
    }
}

#[test]
fn smoke_compile_argmax_embedding_pointwise_and_norms() {
    compile_cases(vec![
        SmokeCase {
            name: "argmax_blocks_f16",
            module_ast: cutile_kernels::argmax::argmax_blocks_f16_module::__module_ast_self,
            module_name: "argmax_blocks_f16_module",
            function_name: "argmax_blocks_f16",
            generics: g(&["64"]),
            strides: vec![
                ("logits", vec![1]),
                ("block_max", vec![1]),
                ("block_idx", vec![1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "lm_head_argmax_blocks_f16",
            module_ast: cutile_kernels::argmax::lm_head_argmax_blocks_f16_module::__module_ast_self,
            module_name: "lm_head_argmax_blocks_f16_module",
            function_name: "lm_head_argmax_blocks_f16",
            generics: g(&["64"]),
            strides: vec![
                ("weights", vec![64, 1]),
                ("hidden", vec![64, 1]),
                ("block_max", vec![1]),
                ("block_idx", vec![1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "argmax_reduce_blocks_to_u32",
            module_ast:
                cutile_kernels::argmax::argmax_reduce_blocks_to_u32_module::__module_ast_self,
            module_name: "argmax_reduce_blocks_to_u32_module",
            function_name: "argmax_reduce_blocks_to_u32",
            generics: g(&["64"]),
            strides: vec![
                ("block_max", vec![1]),
                ("block_idx", vec![1]),
                ("out", vec![1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "embedding_batch_f16",
            module_ast: cutile_kernels::embeddings::embedding_batch_f16_module::__module_ast_self,
            module_name: "embedding_batch_f16_module",
            function_name: "embedding_batch_f16",
            generics: g(&["64", "32"]),
            strides: vec![
                ("token_ids", vec![1]),
                ("table", vec![64, 1]),
                ("out", vec![32, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "add_2d_f16",
            module_ast: cutile_kernels::pointwise::add_2d_f16_module::__module_ast_self,
            module_name: "add_2d_f16_module",
            function_name: "add_2d_f16",
            generics: g(&["32"]),
            strides: vec![
                ("out", vec![32, 1]),
                ("lhs", vec![64, 1]),
                ("rhs", vec![64, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "silu_mul_2d_f16",
            module_ast: cutile_kernels::pointwise::silu_mul_2d_f16_module::__module_ast_self,
            module_name: "silu_mul_2d_f16_module",
            function_name: "silu_mul_2d_f16",
            generics: g(&["32"]),
            strides: vec![
                ("out", vec![32, 1]),
                ("gate", vec![64, 1]),
                ("up", vec![64, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "gather_row_f16",
            module_ast: cutile_kernels::pointwise::gather_row_f16_module::__module_ast_self,
            module_name: "gather_row_f16_module",
            function_name: "gather_row_f16",
            generics: g(&["32"]),
            strides: vec![("src", vec![64, 1]), ("out", vec![1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "rms_norm_f16",
            module_ast: cutile_kernels::norms::rms_norm_f16_module::__module_ast_self,
            module_name: "rms_norm_f16_module",
            function_name: "rms_norm_f16",
            generics: g(&["64", "32"]),
            strides: vec![("x", vec![64, 1]), ("w", vec![1]), ("out", vec![64, 1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "add_rms_norm_f16",
            module_ast: cutile_kernels::norms::add_rms_norm_f16_module::__module_ast_self,
            module_name: "add_rms_norm_f16_module",
            function_name: "add_rms_norm_f16",
            generics: g(&["64", "32"]),
            strides: vec![
                ("residual", vec![64, 1]),
                ("x", vec![64, 1]),
                ("w", vec![1]),
                ("out", vec![64, 1]),
                ("residual_out", vec![64, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "qk_norm_f16",
            module_ast: cutile_kernels::norms::qk_norm_f16_module::__module_ast_self,
            module_name: "qk_norm_f16_module",
            function_name: "qk_norm_f16",
            generics: g(&["64", "32"]),
            strides: vec![
                ("q", vec![64, 1]),
                ("k", vec![64, 1]),
                ("q_weight", vec![1]),
                ("k_weight", vec![1]),
                ("out", vec![64, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
    ]);
}

#[test]
fn smoke_compile_sort() {
    compile_cases(vec![
        SmokeCase {
            name: "rank_by_key_probe",
            module_ast: cutile_kernels::sort::sort_kernels::__module_ast_self,
            module_name: "sort_kernels",
            function_name: "rank_by_key_probe",
            generics: g(&["1024", "16"]),
            strides: vec![("digit", vec![1]), ("rank", vec![1]), ("counts", vec![1])],
            grid: Some((1, 1, 1)),
        },
        // The hand-checkable GPU test's small shape. The device JIT rejects
        // non-power-of-two tile dimensions, so the small case is 8/4.
        SmokeCase {
            name: "rank_by_key_probe_small",
            module_ast: cutile_kernels::sort::sort_kernels::__module_ast_self,
            module_name: "sort_kernels",
            function_name: "rank_by_key_probe",
            generics: g(&["8", "4"]),
            strides: vec![("digit", vec![1]), ("rank", vec![1]), ("counts", vec![1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "rank_by_key_loop",
            module_ast: cutile_kernels::sort::sort_kernels::__module_ast_self,
            module_name: "sort_kernels",
            function_name: "rank_by_key_loop",
            generics: g(&["1024", "16"]),
            strides: vec![("digit", vec![1]), ("rank", vec![1]), ("counts", vec![1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "sort_by_key",
            module_ast: cutile_kernels::sort::sort_kernels::__module_ast_self,
            module_name: "sort_kernels",
            function_name: "sort_by_key",
            generics: g(&["256", "16"]),
            strides: vec![
                ("keys", vec![1]),
                ("payload", vec![1]),
                ("sorted_keys", vec![1]),
                ("sorted_payload", vec![1]),
            ],
            grid: Some((1, 1, 1)),
        },
    ]);
}

#[test]
fn smoke_compile_positional_and_kv_cache() {
    compile_cases(vec![
        SmokeCase {
            name: "rope_seq_f16",
            module_ast: cutile_kernels::positional::rope_seq_f16_module::__module_ast_self,
            module_name: "rope_seq_f16_module",
            function_name: "rope_seq_f16",
            generics: g(&["64", "32"]),
            strides: vec![
                ("x", vec![512, 64, 1]),
                ("inv_freq", vec![1]),
                ("out", vec![32, 32, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "rope_seq_dynpos_f16",
            module_ast: cutile_kernels::positional::rope_seq_dynpos_f16_module::__module_ast_self,
            module_name: "rope_seq_dynpos_f16_module",
            function_name: "rope_seq_dynpos_f16",
            generics: g(&["64", "32"]),
            strides: vec![
                ("x", vec![512, 64, 1]),
                ("inv_freq", vec![1]),
                ("position_start", vec![1]),
                ("out", vec![32, 32, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "qk_rope_dynpos_f16",
            module_ast: cutile_kernels::positional::qk_rope_dynpos_f16_module::__module_ast_self,
            module_name: "qk_rope_dynpos_f16_module",
            function_name: "qk_rope_dynpos_f16",
            generics: g(&["64", "32", "1"]),
            strides: vec![
                ("q", vec![512, 64, 1]),
                ("k", vec![512, 64, 1]),
                ("inv_freq", vec![1]),
                ("position_start", vec![1]),
                ("out", vec![32, 32, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "kv_cache_update_seq_f16",
            module_ast: cutile_kernels::kv_cache::kv_cache_update_seq_f16_module::__module_ast_self,
            module_name: "kv_cache_update_seq_f16_module",
            function_name: "kv_cache_update_seq_f16",
            generics: g(&["64", "32", "16"]),
            strides: vec![
                ("new_k", vec![512, 64, 1]),
                ("new_v", vec![512, 64, 1]),
                ("k_cache", vec![512, 32, 1]),
                ("v_cache", vec![512, 32, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "kv_cache_update_seq_dynpos_f16",
            module_ast:
                cutile_kernels::kv_cache::kv_cache_update_seq_dynpos_f16_module::__module_ast_self,
            module_name: "kv_cache_update_seq_dynpos_f16_module",
            function_name: "kv_cache_update_seq_dynpos_f16",
            generics: g(&["64", "32", "128"]),
            strides: vec![
                ("new_k", vec![512, 64, 1]),
                ("new_v", vec![512, 64, 1]),
                ("k_cache", vec![8192, 32, 1]),
                ("v_cache", vec![8192, 32, 1]),
                ("position_start", vec![1]),
            ],
            grid: Some((1, 1, 1)),
        },
    ]);
}

#[test]
fn smoke_compile_attention() {
    compile_cases(vec![
        SmokeCase {
            name: "flash_attn_causal_seq_f16",
            module_ast: cutile_kernels::attention::flash_attn_causal_seq_f16_module::__module_ast_self,
            module_name: "flash_attn_causal_seq_f16_module",
            function_name: "flash_attn_causal_seq_f16",
            generics: g(&["16", "32", "64"]),
            strides: vec![
                ("q", vec![2048, 64, 1]),
                ("k", vec![2048, 64, 1]),
                ("v", vec![2048, 64, 1]),
                ("out", vec![64, 64, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "flash_attn_causal_seq_dynpos_f16",
            module_ast:
                cutile_kernels::attention::flash_attn_causal_seq_dynpos_f16_module::__module_ast_self,
            module_name: "flash_attn_causal_seq_dynpos_f16_module",
            function_name: "flash_attn_causal_seq_dynpos_f16",
            generics: g(&["16", "32", "64"]),
            strides: vec![
                ("q", vec![2048, 64, 1]),
                ("k", vec![2048, 64, 1]),
                ("v", vec![2048, 64, 1]),
                ("out", vec![64, 64, 1]),
                ("position_start", vec![1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "fmha_prefill_causal",
            module_ast: cutile_kernels::attention::fmha_prefill_causal_module::__module_ast_self,
            module_name: "fmha_prefill_causal_module",
            function_name: "fmha_prefill_causal",
            generics: g(&["16", "32", "64", "1", "1", "1"]),
            strides: vec![
                ("q", vec![2048, 64, 1]),
                ("k", vec![2048, 64, 1]),
                ("v", vec![2048, 64, 1]),
                ("out", vec![64, 64, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "fmha_prefill_gqa",
            module_ast: cutile_kernels::attention::fmha_prefill_gqa_module::__module_ast_self,
            module_name: "fmha_prefill_gqa_module",
            function_name: "fmha_prefill_gqa",
            generics: g(&["16", "32", "64", "4", "64", "1", "1", "1"]),
            strides: vec![
                ("q", vec![2048, 64, 1]),
                ("k", vec![2048, 64, 1]),
                ("v", vec![2048, 64, 1]),
                ("out", vec![256, 64, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "fmha_causal",
            module_ast: cutile_kernels::attention::fmha_causal_module::__module_ast_self,
            module_name: "fmha_causal_module",
            function_name: "fmha_causal",
            generics: g(&["16", "32", "64", "1", "1"]),
            strides: vec![
                ("q", vec![2048, 64, 1]),
                ("k", vec![2048, 64, 1]),
                ("v", vec![2048, 64, 1]),
                ("out", vec![64, 64, 1]),
                ("position_start", vec![1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "fmha_decode_gqa_split",
            module_ast: cutile_kernels::attention::fmha_decode_gqa_split_module::__module_ast_self,
            module_name: "fmha_decode_gqa_split_module",
            function_name: "fmha_decode_gqa_split",
            generics: g(&["4", "32", "64", "4", "1"]),
            strides: vec![
                ("q", vec![256, 64, 1]),
                ("k", vec![2048, 64, 1]),
                ("v", vec![2048, 64, 1]),
                ("att_out", vec![256, 64, 1]),
                ("lse_out", vec![4, 1]),
                ("position_start", vec![1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "splitk_reduce_merge",
            module_ast: cutile_kernels::attention::splitk_reduce_merge_module::__module_ast_self,
            module_name: "splitk_reduce_merge_module",
            function_name: "splitk_reduce_merge",
            generics: g(&["4", "64", "32", "4", "16", "1"]),
            strides: vec![
                ("att_partial", vec![1024, 64, 1]),
                ("lse_partial", vec![16, 1]),
                ("out", vec![128, 32, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
    ]);
}

#[test]
fn smoke_compile_experimental() {
    use cutile_kernels::experimental::kvbm::{
        contiguous_to_stacked_f16_generics, stacked_to_contiguous_f16_generics, ContiguousLayout,
        StackedLayout,
    };

    compile_cases(vec![
        SmokeCase {
            name: "fmha_prefill_gqa_lpt",
            module_ast:
                cutile_kernels::experimental::attention::fmha_prefill_gqa_lpt_module::__module_ast_self,
            module_name: "fmha_prefill_gqa_lpt_module",
            function_name: "fmha_prefill_gqa_lpt",
            generics: g(&["16", "32", "64", "4", "64", "1", "1", "1", "1", "1"]),
            strides: vec![],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "fmha_prefill_gqa_lpt_strided",
            module_ast:
                cutile_kernels::experimental::attention::fmha_prefill_gqa_lpt_module::__module_ast_self,
            module_name: "fmha_prefill_gqa_lpt_module",
            function_name: "fmha_prefill_gqa_lpt_strided",
            generics: g(&["16", "32", "64", "4", "64", "1", "1", "1", "1", "1"]),
            strides: vec![],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "attention_decode_kernel_grouped",
            module_ast:
                cutile_kernels::experimental::attention::attention_decode_kernel_grouped_module::__module_ast_self,
            module_name: "attention_decode_kernel_grouped_module",
            function_name: "attention_decode_kernel_grouped",
            generics: g(&["f16", "64", "32", "64", "4", "4", "4"]),
            strides: vec![],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "qk_norm_rope_kv_prefill_raw_f16",
            module_ast:
                cutile_kernels::experimental::fused_transformer::qk_norm_rope_kv_prefill_raw_f16_module::__module_ast_self,
            module_name: "qk_norm_rope_kv_prefill_raw_f16_module",
            function_name: "qk_norm_rope_kv_prefill_raw_f16",
            generics: g(&["64", "32", "128"]),
            strides: vec![],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "qk_norm_rope_kv_decode_raw_f16",
            module_ast:
                cutile_kernels::experimental::fused_transformer::qk_norm_rope_kv_decode_raw_f16_module::__module_ast_self,
            module_name: "qk_norm_rope_kv_decode_raw_f16_module",
            function_name: "qk_norm_rope_kv_decode_raw_f16",
            generics: g(&["64", "32", "128"]),
            strides: vec![("position_start", vec![1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "copy_stacked_to_contiguous_f16",
            module_ast:
                cutile_kernels::experimental::kvbm::copy_stacked_to_contiguous_f16_module::__module_ast_self,
            module_name: "copy_stacked_to_contiguous_f16_module",
            function_name: "copy_stacked_to_contiguous_f16",
            generics: stacked_to_contiguous_f16_generics(
                StackedLayout::Nhd,
                ContiguousLayout::Universal,
                16,
                32,
            ),
            strides: vec![("stacked_tensors", vec![1]), ("contiguous_tensors", vec![1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "copy_contiguous_to_stacked_f16",
            module_ast:
                cutile_kernels::experimental::kvbm::copy_contiguous_to_stacked_f16_module::__module_ast_self,
            module_name: "copy_contiguous_to_stacked_f16_module",
            function_name: "copy_contiguous_to_stacked_f16",
            generics: contiguous_to_stacked_f16_generics(
                StackedLayout::Nhd,
                ContiguousLayout::Universal,
                16,
                32,
            ),
            strides: vec![("stacked_tensors", vec![1]), ("contiguous_tensors", vec![1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "group_gemm_f16_nt_desc",
            module_ast:
                cutile_kernels::experimental::moe::group_gemm_f16_nt_desc_module::__module_ast_self,
            module_name: "group_gemm_f16_nt_desc_module",
            function_name: "group_gemm_f16_nt_desc",
            generics: g(&["16", "16", "32", "120"]),
            strides: vec![
                ("a_ptrs", vec![1]),
                ("b_ptrs", vec![1]),
                ("c_ptrs", vec![1]),
                ("a_metas", vec![8, 1]),
                ("b_metas", vec![8, 1]),
                ("c_metas", vec![8, 1]),
            ],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "add_rms_norm_decode_raw_f16",
            module_ast:
                cutile_kernels::experimental::norms::add_rms_norm_decode_raw_f16_module::__module_ast_self,
            module_name: "add_rms_norm_decode_raw_f16_module",
            function_name: "add_rms_norm_decode_raw_f16",
            generics: g(&["64", "32"]),
            strides: vec![],
            grid: Some((1, 1, 1)),
        },
    ]);
}

#[test]
fn smoke_compile_grout_variants() {
    compile_cases(vec![
        SmokeCase {
            name: "add_vec_f16",
            module_ast: cutile_kernels::pointwise::add_vec_f16_module::__module_ast_self,
            module_name: "add_vec_f16_module",
            function_name: "add_vec_f16",
            generics: g(&["32"]),
            strides: vec![("out", vec![1]), ("lhs", vec![1]), ("rhs", vec![1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "silu_mul_vec_f16",
            module_ast: cutile_kernels::pointwise::silu_mul_vec_f16_module::__module_ast_self,
            module_name: "silu_mul_vec_f16_module",
            function_name: "silu_mul_vec_f16",
            generics: g(&["32"]),
            strides: vec![("out", vec![1]), ("gate", vec![1]), ("up", vec![1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "embedding_f16",
            module_ast: cutile_kernels::embeddings::embedding_f16_module::__module_ast_self,
            module_name: "embedding_f16_module",
            function_name: "embedding_f16",
            generics: g(&["64", "32"]),
            strides: vec![("token_ids", vec![1]), ("table", vec![64, 1]), ("out", vec![64, 1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "rope_f16",
            module_ast: cutile_kernels::positional::rope_f16_module::__module_ast_self,
            module_name: "rope_f16_module",
            function_name: "rope_f16",
            generics: g(&["64", "32"]),
            strides: vec![("x", vec![64, 1]), ("inv_freq", vec![1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "kv_cache_update_f16",
            module_ast: cutile_kernels::kv_cache::kv_cache_update_f16_module::__module_ast_self,
            module_name: "kv_cache_update_f16_module",
            function_name: "kv_cache_update_f16",
            generics: g(&["64", "32", "128"]),
            strides: vec![("new_k", vec![64, 1]), ("new_v", vec![64, 1]), ("k_cache", vec![8192, 64, 1]), ("v_cache", vec![8192, 64, 1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "flash_attn_f16",
            module_ast: cutile_kernels::attention::flash_attn_f16_module::__module_ast_self,
            module_name: "flash_attn_f16_module",
            function_name: "flash_attn_f16",
            generics: g(&["16", "32", "64"]),
            strides: vec![("q", vec![8192, 64, 1]), ("k", vec![8192, 64, 1]), ("v", vec![8192, 64, 1]), ("out", vec![8192, 64, 1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "flash_attn_causal_f16",
            module_ast: cutile_kernels::attention::flash_attn_causal_f16_module::__module_ast_self,
            module_name: "flash_attn_causal_f16_module",
            function_name: "flash_attn_causal_f16",
            generics: g(&["16", "32", "64"]),
            strides: vec![("q", vec![8192, 64, 1]), ("k", vec![8192, 64, 1]), ("v", vec![8192, 64, 1]), ("out", vec![8192, 64, 1])],
            grid: Some((1, 1, 1)),
        },
        SmokeCase {
            name: "gemm_f16",
            module_ast: cutile_kernels::experimental::gemm::gemm_f16_module::__module_ast_self,
            module_name: "gemm_f16_module",
            function_name: "gemm_f16",
            generics: g(&["16", "32", "32", "64"]),
            strides: vec![("z", vec![32, 1]), ("x", vec![64, 1]), ("y", vec![32, 1])],
            grid: Some((2, 1, 1)),
        },
        SmokeCase {
            name: "rms_norm_persistent_f16",
            module_ast: cutile_kernels::experimental::norms::rms_norm_persistent_f16_module::__module_ast_self,
            module_name: "rms_norm_persistent_f16_module",
            function_name: "rms_norm_persistent_f16",
            generics: g(&["64", "32"]),
            strides: vec![],
            grid: Some((2, 1, 1)),
        },
    ]);
}

#[test]
fn smoke_compile_split_prefill_schedules() {
    // Exercise swizzled LPT, q-major LPT, head-major LPT, and forward swizzle.
    for schedule in 0..=3 {
        for even_k in 0..=1 {
            compile_cases(vec![
        SmokeCase {
            name: "fmha_prefill_gqa_lpt_split",
            module_ast: cutile_kernels::experimental::attention::fmha_prefill_gqa_lpt_split_module::__module_ast_self,
            module_name: "fmha_prefill_gqa_lpt_split_module",
            function_name: "fmha_prefill_gqa_lpt_split",
            generics: g(&["16", "32", "64", "2", "32", &even_k.to_string(), "4", "128", "1", &schedule.to_string()]),
            strides: vec![],
            grid: Some((6, 4, 1)),
        },
        SmokeCase {
            name: "fmha_prefill_gqa_lpt_split_strided",
            module_ast: cutile_kernels::experimental::attention::fmha_prefill_gqa_lpt_split_module::__module_ast_self,
            module_name: "fmha_prefill_gqa_lpt_split_module",
            function_name: "fmha_prefill_gqa_lpt_split_strided",
            generics: g(&["16", "32", "64", "2", "32", &even_k.to_string(), "4", "128", "1", &schedule.to_string()]),
            strides: vec![],
            grid: Some((6, 4, 1)),
        },
        SmokeCase {
            name: "prefill_splitk_reduce_merge",
            module_ast: cutile_kernels::experimental::attention::prefill_splitk_reduce_merge_module::__module_ast_self,
            module_name: "prefill_splitk_reduce_merge_module",
            function_name: "prefill_splitk_reduce_merge",
            generics: g(&["16", "2", "64", "32", "32", "4", "128", &schedule.to_string(), "1"]),
            strides: vec![],
            grid: Some((6, 2, 1)),
        },
            ]);
        }
    }
}

#[test]
fn smoke_compile_nvfp4_moe() {
    for target in ["sm_100", "sm_120"] {
        for version in [BytecodeVersion::V13_3, BytecodeVersion::V13_4] {
            compile_cases_for_target(
                vec![
                    SmokeCase {
                        name: "routing_group_pairwise_kernel",
                        module_ast:
                            cutile_kernels::experimental::nvfp4_moe::kernels::__module_ast_self,
                        module_name: "kernels",
                        function_name: "routing_group_pairwise_kernel",
                        generics: g(&[]),
                        strides: vec![
                            ("group_tokens", vec![16, 1]),
                            ("group_experts", vec![1]),
                            ("group_limits", vec![1]),
                            ("expanded_to_permuted", vec![4, 1]),
                            ("num_groups", vec![1]),
                            ("expert_ids", vec![4, 1]),
                        ],
                        grid: Some((1, 1, 1)),
                    },
                    SmokeCase {
                        name: "routing_group_histogram_kernel",
                        module_ast:
                            cutile_kernels::experimental::nvfp4_moe::kernels::__module_ast_self,
                        module_name: "kernels",
                        function_name: "routing_group_histogram_kernel",
                        generics: g(&["1024", "8"]),
                        strides: vec![
                            ("group_tokens", vec![16, 1]),
                            ("group_experts", vec![1]),
                            ("group_limits", vec![1]),
                            ("expanded_to_permuted", vec![4, 1]),
                            ("num_groups", vec![1]),
                            ("expert_ids", vec![4, 1]),
                            ("expert_counts", vec![1]),
                            ("expert_offsets", vec![1]),
                        ],
                        grid: Some((1, 1, 1)),
                    },
                    SmokeCase {
                        name: "nvfp4_quantize_kernel",
                        module_ast:
                            cutile_kernels::experimental::nvfp4_moe::kernels::__module_ast_self,
                        module_name: "kernels",
                        function_name: "nvfp4_quantize_kernel",
                        generics: g(&["1024", "512", "64", "64", "16", "64"]),
                        strides: vec![
                            ("packed_out", vec![512, 1]),
                            ("scales_out", vec![64, 1]),
                            ("input", vec![1024, 1]),
                        ],
                        grid: Some((1, 1, 1)),
                    },
                    SmokeCase {
                        name: "grouped_fc1_kernel",
                        module_ast:
                            cutile_kernels::experimental::nvfp4_moe::kernels::__module_ast_self,
                        module_name: "kernels",
                        function_name: "grouped_fc1_kernel",
                        generics: g(&[
                            "128", "4", "16", "512", "8", "256", "32", "64", "8", "1", "1", "16",
                            "8", "16", "8", "16",
                        ]),
                        strides: vec![
                            ("inter_out", vec![8192, 512, 1]),
                            ("inter_scales", vec![1024, 16, 1]),
                            ("hidden", vec![512, 1]),
                            ("hidden_scales", vec![64, 1]),
                            ("group_tokens", vec![16, 1]),
                            ("group_experts", vec![1]),
                            ("group_limits", vec![1]),
                            ("num_groups", vec![1]),
                            ("w_up", vec![512, 1]),
                            ("w_up_scales", vec![8192, 512, 256, 1]),
                            ("w_up_global", vec![1]),
                        ],
                        grid: Some((8, 8, 1)),
                    },
                    SmokeCase {
                        name: "grouped_fc2_kernel",
                        module_ast:
                            cutile_kernels::experimental::nvfp4_moe::kernels::__module_ast_self,
                        module_name: "kernels",
                        function_name: "grouped_fc2_kernel",
                        generics: g(&[
                            "128", "4", "16", "512", "8", "256", "32", "4096", "1", "1", "1",
                        ]),
                        strides: vec![
                            ("grouped_out", vec![16384, 1024, 1]),
                            ("inter", vec![8192, 512, 1]),
                            ("inter_scales", vec![1024, 16, 1]),
                            ("group_experts", vec![1]),
                            ("num_groups", vec![1]),
                            ("w_down", vec![512, 1]),
                            ("w_down_scales", vec![8192, 1]),
                            ("w_down_global", vec![1]),
                        ],
                        grid: Some((8, 8, 1)),
                    },
                    SmokeCase {
                        name: "finalize_kernel",
                        module_ast:
                            cutile_kernels::experimental::nvfp4_moe::kernels::__module_ast_self,
                        module_name: "kernels",
                        function_name: "finalize_kernel",
                        generics: g(&["256"]),
                        strides: vec![
                            ("out", vec![1024, 1]),
                            ("grouped", vec![16384, 1024, 1]),
                            ("expanded_to_permuted", vec![4, 1]),
                            ("routing_weights", vec![4, 1]),
                        ],
                        grid: Some((1, 4, 1)),
                    },
                ],
                target,
                Some(version),
            );
        }
    }
}

#[test]
fn smoke_compile_gemm_memory_variants() {
    use cutile_kernels::experimental::gemm_variants::kernels;
    let mut cases = Vec::new();
    for mode in ["0", "1", "2"] {
        cases.push(SmokeCase {
            name: "gemm",
            module_ast: kernels::__module_ast_self,
            module_name: "kernels",
            function_name: "gemm",
            generics: g(&["32", "32", "32", "1", mode]),
            strides: vec![("a", vec![96, 1]), ("b", vec![80, 1]), ("c", vec![80, 1])],
            grid: Some((2, 3, 1)),
        });
    }
    for (entry, generics) in [
        ("gemm_transposed", g(&["32", "32", "32", "1"])),
        ("gemm_gather", g(&["32", "32", "32", "1", "1024", "1024"])),
    ] {
        cases.push(SmokeCase {
            name: entry,
            module_ast: kernels::__module_ast_self,
            module_name: "kernels",
            function_name: entry,
            generics,
            strides: vec![("a", vec![71, 1]), ("b", vec![53, 1]), ("c", vec![53, 1])],
            grid: Some((2, 2, 1)),
        });
    }
    compile_cases(cases);
}

#[test]
fn smoke_compile_causal_attention_variants() {
    use cutile_kernels::experimental::attention_f16::kernels;
    let mut cases = Vec::new();
    for (entry, generics, blocks) in [
        ("single", g(&["16", "32", "32", "1", "19"]), 2),
        ("tail", g(&["16", "64", "32", "16", "73"]), 5),
        ("causal", g(&["64", "128", "32", "279"]), 5),
    ] {
        cases.push(SmokeCase {
            name: entry,
            module_ast: kernels::__module_ast_self,
            module_name: "kernels",
            function_name: entry,
            generics,
            strides: vec![
                ("o", vec![64, 32, 1]),
                ("q", vec![64, 32, 1]),
                ("k", vec![64, 32, 1]),
                ("v", vec![64, 32, 1]),
            ],
            grid: Some((blocks, 2, 1)),
        });
    }
    compile_cases(cases);
}

#[test]
fn smoke_compile_routed_fp16_moe() {
    use cutile_kernels::experimental::moe_f16::kernels;
    let mut entries = vec![
        ("prepare_small", g(&["10", "16", "64", "1280"])),
        ("prepare_large", g(&["138", "256", "17664"])),
        ("schedule", g(&["4", "4", "64"])),
        ("pack_input", g(&["256", "2", "64", "138", "7", "16384"])),
    ];
    for packed in ["false", "true"] {
        for entry in ["fc1", "fc2"] {
            entries.push((
                entry,
                g(&[
                    "256", "256", "4", "2", "64", "64", "64", "138", "7", packed, "4096", "4096",
                ]),
            ));
        }
    }
    compile_cases_for_target(
        entries
            .into_iter()
            .map(|(entry, generics)| SmokeCase {
                name: entry,
                module_ast: kernels::__module_ast_self,
                module_name: "kernels",
                function_name: entry,
                generics,
                strides: vec![],
                grid: Some((4, 1, 1)),
            })
            .collect(),
        TARGET,
        Some(BytecodeVersion::V13_5),
    );
}
