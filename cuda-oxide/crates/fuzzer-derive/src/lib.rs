/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! `#[derive(TraceValue)]` for the cuda-oxide differential fuzzer.
//!
//! `fuzzer` re-exports this derive next to its `TraceValue` trait. The
//! expansion names `::fuzzer::TraceValue`, so a crate that uses the derive has
//! to depend on `fuzzer`.

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, parse_macro_input, parse_quote};

/// Trace fields in declaration order. For enums, write the zero-based variant
/// index before the active fields so equal payloads in different variants differ.
#[proc_macro_derive(TraceValue)]
pub fn derive_trace_value(input: TokenStream) -> TokenStream {
    let mut input = parse_macro_input!(input as DeriveInput);
    let name = &input.ident;
    let body = match &input.data {
        Data::Struct(data) => {
            let fields = data.fields.members();
            quote! { #( ::fuzzer::TraceValue::trace_write(self.#fields); )* }
        }
        Data::Enum(data) => {
            let arms = data.variants.iter().enumerate().map(|(index, variant)| {
                let tag = index as u32;
                let variant_name = &variant.ident;
                let fields = variant.fields.members();
                let bindings: Vec<_> = (0..variant.fields.len())
                    .map(|i| format_ident!("__field{i}"))
                    .collect();
                quote! {
                    Self::#variant_name { #(#fields: #bindings),* } => {
                        ::fuzzer::TraceValue::trace_write(#tag );
                        #( ::fuzzer::TraceValue::trace_write(#bindings); )*
                    }
                }
            });
            quote! { match self { #(#arms),* } }
        }
        Data::Union(_) => {
            return syn::Error::new_spanned(name, "TraceValue does not support unions")
                .to_compile_error()
                .into();
        }
    };
    for param in input.generics.type_params_mut() {
        param.bounds.push(parse_quote!(::fuzzer::TraceValue));
    }
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    quote! {
        impl #impl_generics ::fuzzer::TraceValue for #name #ty_generics #where_clause {
            #[inline]
            fn trace_write(self) {
                #body
            }
        }
    }
    .into()
}
