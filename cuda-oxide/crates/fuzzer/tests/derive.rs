/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use fuzzer::{TraceValue, dump_var, trace_finish, trace_reset};

#[derive(Clone, Copy, TraceValue)]
struct Inner {
    a: usize,
    b: u8,
}

#[derive(TraceValue)]
enum Choice {
    Named { inner: Inner },
    Tuple(Inner),
    Empty,
}

#[derive(TraceValue)]
struct Outer<T>(T, [Inner; 1]);

fn trace(value: impl TraceValue) -> u64 {
    trace_reset();
    dump_var((value,));
    trace_finish()
}

/// Every assertion lives in one test: the trace is a single `static mut`, and
/// cargo runs test functions on parallel threads, which would race on it.
#[test]
fn nested_adts_trace_only_the_active_variant_and_its_fields() {
    let inner = Inner { a: 42, b: 215 };
    let fields = (42_usize, 215_u8);
    assert_eq!(trace(inner), trace(fields));
    assert_eq!(trace(Choice::Named { inner }), trace((0_u32, fields)));
    assert_eq!(trace(Choice::Tuple(inner)), trace((1_u32, fields)));
    assert_eq!(trace(Choice::Empty), trace(2_u32));
    assert_eq!(
        trace(Outer(Choice::Tuple(inner), [inner])),
        trace((1_u32, fields, fields))
    );
}
