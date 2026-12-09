/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Sort each tile of 128 signed keys with CUB inside a cuTile Rust kernel.

use cutile::prelude::*;
use cutile::tile_kernel::CompileOptions;

#[path = "block_radix_sort/provider.rs"]
mod provider;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    /// # Safety
    /// Link the example's tile library and launch with four worker warps per CTA.
    #[cutile::foreign]
    pub unsafe fn block_radix_sort_i32(#[inout] keys: Tile<i32, { [128] }>)
        -> Tile<i32, { [128] }>;

    /// # Safety
    /// The launch must satisfy the provider and warp-count requirements of `block_radix_sort_i32`.
    #[cutile::entry()]
    unsafe fn sort_tiles(keys: &mut Tensor<i32, { [128] }>) {
        // SAFETY: the launch supplies the provider and its 128 participating threads.
        let sorted = unsafe { block_radix_sort_i32(keys.load()) };
        keys.store(sorted);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if !cutile_examples::requirements::FOREIGN_CALL.check("block_radix_sort", 0)? {
        return Ok(());
    }
    let build_dir = tempfile::tempdir()?;
    let Some(library) = provider::build(build_dir.path())? else {
        return Ok(());
    };

    const TILE_SIZE: usize = 128;
    let mut keys: Vec<i32> = (0..401)
        .map(|i| match i % 13 {
            0 => i32::MIN,
            1 => i32::MAX,
            _ => (i * 73) % 101 - 50,
        })
        .collect();
    let len = keys.len();
    let mut expected = keys.clone();
    for tile in expected.chunks_mut(TILE_SIZE) {
        tile.sort_unstable();
    }

    // Pad the last tile with the largest key so every real key survives the sort.
    keys.resize(len.next_multiple_of(TILE_SIZE), i32::MAX);
    let keys = api::copy_host_vec_to_device(&Arc::new(keys))
        .sync()?
        .partition([TILE_SIZE]);
    let options = CompileOptions::new()
        .num_worker_warps_per_cta(4)
        .tile_library(library);
    // SAFETY: the example's CUB provider is built for this GPU and uses four worker warps.
    let (keys,) = unsafe { kernels::sort_tiles(keys) }
        .compile_options(options)
        .sync()?;
    let sorted = keys.unpartition().to_host_vec().sync()?;
    assert_eq!(&sorted[..len], expected);
    assert!(sorted[len..].iter().all(|&key| key == i32::MAX));
    println!("Verified {len} signed keys, sorted independently in tiles of {TILE_SIZE}.");
    Ok(())
}
