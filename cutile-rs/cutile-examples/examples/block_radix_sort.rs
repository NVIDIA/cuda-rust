/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Sort independent tiles of signed keys with CUB inside a cuTile Rust kernel.

use cutile::prelude::*;
use cutile::tile_kernel::{CompileOptions, TileLibrarySpec};

#[path = "block_radix_sort/provider.rs"]
mod provider;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    /// # Safety
    /// Link a matching CUB specialization and call collectively with `N / 32` worker warps per CTA.
    #[cutile::foreign]
    pub unsafe fn block_radix_sort_i32<const N: i32>(
        #[inout] keys: Tile<i32, { [N] }>,
    ) -> Tile<i32, { [N] }>;

    /// # Safety
    /// The launch must satisfy the provider and warp-count requirements of `block_radix_sort_i32`.
    #[cutile::entry()]
    unsafe fn sort_tiles<const N: i32>(keys: &mut Tensor<i32, { [N] }>) {
        // SAFETY: the launcher supplies the CUB provider and N participating threads.
        let sorted = unsafe { block_radix_sort_i32::<N>(keys.load()) };
        keys.store(sorted);
    }
}

fn verify(tile_size: usize, library: &TileLibrarySpec) -> Result<(), Box<dyn std::error::Error>> {
    if !provider::SPECIALIZATIONS
        .iter()
        .any(|&(n, _)| n == tile_size)
    {
        return Err(format!("unsupported block size {tile_size}").into());
    }
    // Even the largest specialization gets two full tiles and a 17-key tail.
    let mut keys: Vec<i32> = (0..2 * 1024 + 17)
        .map(|i| match i % 13 {
            0 => i32::MIN,
            1 => i32::MAX,
            _ => (i * 73) % 101 - 50,
        })
        .collect();
    let len = keys.len();
    let mut expected = keys.clone();
    for tile in expected.chunks_mut(tile_size) {
        tile.sort_unstable();
    }

    // Pad the last tile with the largest key so every real key survives the sort.
    keys.resize(len.next_multiple_of(tile_size), i32::MAX);
    // The host chooses the partition at runtime. The JIT binds the entry's N to its width.
    let keys = api::copy_host_vec_to_device(&Arc::new(keys))
        .sync()?
        .partition([tile_size]);
    let options = CompileOptions::new()
        .num_worker_warps_per_cta((tile_size / 32) as i32)
        .tile_library(library.clone());
    // SAFETY: the provider and the partition use one key per participating thread.
    let (keys,) = unsafe { kernels::sort_tiles(keys) }
        .compile_options(options)
        .sync()?;
    let sorted = keys.unpartition().to_host_vec().sync()?;
    assert_eq!(&sorted[..len], expected);
    assert!(sorted[len..].iter().all(|&key| key == i32::MAX));
    println!("Verified {len} signed keys, sorted independently in tiles of {tile_size}.");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sizes = std::env::args()
        .skip(1)
        .map(|arg| arg.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    if sizes.is_empty() {
        sizes.extend([128, 256]);
    }
    if !cutile_examples::requirements::FOREIGN_CALL.check("block_radix_sort", 0)? {
        return Ok(());
    }
    let build_dir = tempfile::tempdir()?;
    let Some(library) = provider::build(build_dir.path())? else {
        return Ok(());
    };
    for tile_size in sizes {
        verify(tile_size, &library)?;
    }
    Ok(())
}
