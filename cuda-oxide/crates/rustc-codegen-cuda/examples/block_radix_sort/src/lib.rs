/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2011-2018, NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
 */

use cuda_device::{device, thread, warp};

/// Map an ordered key to its unsigned radix representation and back.
pub trait RadixKey: Copy {
    const MAX: Self;
    fn encode(self) -> u32;
    fn decode(bits: u32) -> Self;
}

impl RadixKey for i32 {
    const MAX: Self = i32::MAX;
    fn encode(self) -> u32 {
        self as u32 ^ 0x8000_0000
    }
    fn decode(bits: u32) -> Self {
        (bits ^ 0x8000_0000) as i32
    }
}

impl RadixKey for u32 {
    const MAX: Self = u32::MAX;
    fn encode(self) -> u32 {
        self
    }
    fn decode(bits: u32) -> Self {
        bits
    }
}

pub const fn rank_words(n: usize) -> usize {
    9 * n + n / 32
}
pub const fn sort_bytes(n: usize, items: usize) -> u32 {
    ((rank_words(n) + n * items) * size_of::<u32>()) as u32
}

/// Stable block-local ranks for one four-bit digit, in blocked input order.
///
/// # Safety
/// All N threads in a 1-D block enter with identical shift (0..=28) and the
/// same aligned shared scratch of at least `rank_words(N)` u32s. Each thread
/// owns ITEMS consecutive keys. Synchronize before repurposing the scratch.
#[device]
#[allow(clippy::needless_range_loop)]
pub unsafe fn rank_digit<const N: usize, const ITEMS: usize>(
    keys: &[u32; ITEMS],
    shift: u32,
    storage: *mut u32,
) -> [u32; ITEMS] {
    const {
        assert!(N >= 32 && N <= 1024 && N.is_multiple_of(32) && ITEMS > 0 && ITEMS <= 65535 / N);
    }
    const FULL: u32 = u32::MAX;
    let tid = thread::threadIdx_x() as usize;
    let lane = warp::lane_id();
    let warp_id = tid / 32;
    for row in 0..9 {
        unsafe { storage.add(row * N + tid).write(0) };
    }
    let mut ranks = [0; ITEMS];
    // The two 16-bit counters in each word count bins d and d+8.
    for i in 0..ITEMS {
        let digit = (keys[i] >> shift) & 15;
        let counter = unsafe { storage.add((digit as usize & 7) * N + tid) };
        let half = (digit >> 3) * 16;
        // With one key per thread the prior count is known at compile time.
        let old = if ITEMS == 1 { 0 } else { unsafe { *counter } };
        ranks[i] = (old >> half) & 0xffff;
        unsafe { counter.write(old + (1 << half)) };
    }
    thread::sync_threads();

    // Each lane rakes nine contiguous counters into registers.
    let segment = unsafe { storage.add(tid * 9) };
    let mut cached = [0u32; 9];
    let mut sum = 0;
    for i in 0..9 {
        cached[i] = unsafe { *segment.add(i) };
        sum += cached[i];
    }
    let mut inclusive = sum;
    for bit in 0..5 {
        let delta = 1 << bit;
        let previous = warp::shuffle_up_sync(FULL, inclusive, delta);
        if lane >= delta {
            inclusive += previous;
        }
    }
    let warp_totals = unsafe { storage.add(9 * N) };
    if lane == 31 {
        unsafe { warp_totals.add(warp_id).write(inclusive) };
    }
    thread::sync_threads();
    let mut total = 0;
    let mut before = inclusive - sum;
    for w in 0..N / 32 {
        let subtotal = unsafe { *warp_totals.add(w) };
        total += subtotal;
        if w < warp_id {
            before += subtotal;
        }
    }
    // All lower-half bins precede every upper-half bin.
    before += total << 16;
    for i in 0..9 {
        unsafe { segment.add(i).write(before) };
        before += cached[i];
    }
    thread::sync_threads();

    for i in 0..ITEMS {
        let digit = (keys[i] >> shift) & 15;
        let packed = unsafe { *storage.add((digit as usize & 7) * N + tid) };
        ranks[i] += (packed >> ((digit >> 3) * 16)) & 0xffff;
    }
    ranks
}

/// Sort a block of keys held in per-thread registers.
///
/// # Safety
/// Same collective launch requirements as `rank_digit`. Provide
/// `sort_bytes(N, ITEMS)` bytes of aligned shared scratch. Synchronize before
/// reusing that scratch after the call.
#[device]
#[allow(clippy::needless_range_loop)]
pub unsafe fn sort_keys<T: RadixKey, const N: usize, const ITEMS: usize>(
    keys: &mut [T; ITEMS],
    storage: *mut u32,
) {
    let tid = thread::threadIdx_x() as usize;
    let exchange = unsafe { storage.add(rank_words(N)) };
    let mut bits = [0; ITEMS];
    for i in 0..ITEMS {
        bits[i] = keys[i].encode();
    }
    for pass in 0..8 {
        let ranks = unsafe { rank_digit::<N, ITEMS>(&bits, pass * 4, storage) };
        for i in 0..ITEMS {
            unsafe { exchange.add(ranks[i] as usize).write(bits[i]) };
        }
        thread::sync_threads();
        for i in 0..ITEMS {
            bits[i] = unsafe { *exchange.add(tid * ITEMS + i) };
        }
        // The first barrier inside the next rank precedes its scatter.
    }
    for i in 0..ITEMS {
        keys[i] = T::decode(bits[i]);
    }
}
