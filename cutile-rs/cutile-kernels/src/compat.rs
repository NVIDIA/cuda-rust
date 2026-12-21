/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// A Rust re-export is enough for host launches. The device JIT also looks up
// imports by absolute module path. Keep the original path on its copy of the
// AST so identically named modules and relative helper imports still resolve.
macro_rules! legacy_group {
    ($name:ident => [$($family:ident :: $group:ident),+]; $($module:ident),+ $(,)?) => {
        pub mod $name {
            $(#[doc(no_inline)] pub use crate::$family::$group::*;)+
            $(
                const _: () = {
                    use cutile_compiler::registry::{linkme, CutileModuleEntry, CUTILE_MODULES};
                    const PATH: &str = concat!(module_path!(), "::", stringify!($module));
                    #[linkme::distributed_slice(CUTILE_MODULES)]
                    #[linkme(crate = linkme)]
                    static ENTRY: CutileModuleEntry = CutileModuleEntry {
                        absolute_path: PATH,
                        build: || {
                            let mut ast = $module::__module_ast_self();
                            ast.set_absolute_path(PATH.to_owned());
                            ast
                        },
                    };
                };
            )+
        }
    };
}

legacy_group!(argmax => [cutile::argmax, tileir::argmax];
    argmax_blocks_f16_module,
    argmax_reduce_blocks_to_u32_module,
    lm_head_argmax_blocks_f16_module,
);
legacy_group!(attention => [tileir::attention];
    causal_attention_body,
    flash_attn_causal_seq_f16_module,
    flash_attn_causal_seq_dynpos_f16_module,
    fmha_prefill_causal_module,
    fmha_prefill_gqa_module,
    fmha_causal_module,
    fmha_decode_gqa_split_module,
    splitk_reduce_merge_module,
    flash_attn_f16_module,
    flash_attn_causal_f16_module,
);
legacy_group!(attention_f32 => [cutile::attention_f32]; kernels);
legacy_group!(embeddings => [cutile::embeddings]; embedding_batch_f16_module, embedding_f16_module);
legacy_group!(kv_cache => [cutile::kv_cache, tileir::kv_cache];
    kv_cache_update_f16_module,
    kv_cache_update_seq_f16_module,
    kv_cache_update_seq_dynpos_f16_module,
);
legacy_group!(linalg => [cutile::linalg]; kernels);
legacy_group!(norms => [tileir::norms]; rms_norm_f16_module, add_rms_norm_f16_module, qk_norm_f16_module);
legacy_group!(pointwise => [cutile::pointwise];
    add_2d_f16_module,
    silu_mul_2d_f16_module,
    gather_row_f16_module,
    add_vec_f16_module,
    silu_mul_vec_f16_module,
    vector_ops,
);
legacy_group!(positional => [cutile::positional, tileir::positional];
    rope_seq_f16_module,
    rope_seq_dynpos_f16_module,
    rope_f16_module,
    qk_rope_dynpos_f16_module,
);
legacy_group!(rowwise => [cutile::rowwise]; kernels);

/// Compatibility imports for the experimental kernels now in [`crate::tileir`].
pub mod experimental {
    legacy_group!(attention => [tileir::attention_scheduled];
        fmha_prefill_gqa_lpt_module,
        attention_decode_kernel_grouped_module,
        fmha_prefill_gqa_lpt_split_module,
        prefill_splitk_reduce_merge_module,
    );
    legacy_group!(attention_f16 => [tileir::attention_f16]; kernels);
    legacy_group!(fused_transformer => [tileir::fused_transformer];
        qk_norm_rope_kv_prefill_raw_f16_module,
        qk_norm_rope_kv_decode_raw_f16_module,
    );
    legacy_group!(gemm => [tileir::gemm]; gemm_f16_module);
    legacy_group!(gemm_narrow_nt => [tileir::gemm_narrow_nt]; kernels);
    legacy_group!(gemm_split_k => [tileir::gemm_split_k]; kernels);
    legacy_group!(gemm_variants => [tileir::gemm_variants]; kernels);
    legacy_group!(kvbm => [tileir::kvbm];
        copy_stacked_to_contiguous_f16_module,
        copy_contiguous_to_stacked_f16_module,
    );
    legacy_group!(moe => [tileir::moe]; group_gemm_f16_nt_desc_module);
    legacy_group!(moe_f16 => [tileir::moe_f16]; kernels);
    legacy_group!(norms => [tileir::norms_decode];
        add_rms_norm_decode_raw_f16_module,
        rms_norm_persistent_f16_module,
    );
    legacy_group!(nvfp4_moe => [tileir::nvfp4_moe]; kernels);
    legacy_group!(qkv => [tileir::qkv]; kernels);

    pub use attention::{
        attention_decode_kernel_grouped, fmha_prefill_gqa_lpt, fmha_prefill_gqa_lpt_split,
        fmha_prefill_gqa_lpt_split_strided, fmha_prefill_gqa_lpt_strided,
        prefill_splitk_reduce_merge,
    };
    pub use fused_transformer::{qk_norm_rope_kv_decode_raw_f16, qk_norm_rope_kv_prefill_raw_f16};
    pub use gemm::gemm_f16;
    pub use kvbm::{copy_contiguous_to_stacked_f16, copy_stacked_to_contiguous_f16};
    pub use moe::group_gemm_f16_nt_desc;
    pub use norms::{add_rms_norm_decode_raw_f16, rms_norm_persistent_f16};
    pub use qkv::fused_qkv;
}
