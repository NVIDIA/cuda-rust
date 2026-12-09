/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Build the example's static tile library for the GPU selected by cuTile.

use cutile::tile_kernel::TileLibrarySpec;
use cutile_compiler::cuda_tile_runtime_utils::ToolkitCapabilities;
use std::env;
use std::error::Error;
use std::fs;
use std::io;
use std::path::Path;
use std::process::Command;

// (keys per block, shared scratch bytes). block_sort.cu checks each allocation
// against the installed CUB specialization at compile time.
pub const SPECIALIZATIONS: &[(usize, usize)] = &[
    (32, 1184),
    (64, 2336),
    (128, 4640),
    (256, 9280),
    (512, 18528),
    (1024, 37056),
];

fn run(command: &mut Command) -> io::Result<()> {
    let tool = command.get_program().to_string_lossy().into_owned();
    let status = command
        .status()
        .map_err(|err| io::Error::new(err.kind(), format!("could not run {tool}: {err}")))?;
    if !status.success() {
        return Err(io::Error::other(format!("{tool} exited with {status}")));
    }
    Ok(())
}

pub fn build(dir: &Path) -> Result<Option<TileLibrarySpec>, Box<dyn Error>> {
    let caps = ToolkitCapabilities::for_device(0)?;
    let sm = caps.target.sm().ok_or("expected an sm_<number> target")?;
    let sources = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/block_radix_sort");
    let configured = env::var_os("CUTILE_TILE_TRANSLATE").filter(|path| !path.is_empty());
    let translate = configured
        .as_deref()
        .unwrap_or("cuda-tile-translate".as_ref());

    // The Tile IR fragment map and the exported CUB function must agree on N.
    let mut catalog = String::from("cuda_tile.module @cub_sort {\n");
    let mut exports = String::new();
    for &(size, bytes) in SPECIALIZATIONS {
        catalog.push_str(
            &include_str!("implementation.mlir.in")
                .replace("{N}", &size.to_string())
                .replace("{BYTES}", &bytes.to_string()),
        );
        exports.push_str(&format!("BLOCK_SORT({size}, {bytes})\n"));
    }
    catalog.push_str("}\n");
    fs::write(dir.join("implementation.mlir"), catalog)?;
    fs::write(dir.join("block_sort_sizes.inc"), exports)?;

    for (name, input) in [
        ("interface", sources.join("interface.mlir")),
        ("implementation", dir.join("implementation.mlir")),
    ] {
        let mut command = Command::new(translate);
        command
            .arg(input)
            .args([
                "--mlir-to-cudatilebc",
                "--preview=simt",
                "--bytecode-version=13.5",
                "-o",
            ])
            .arg(dir.join(format!("{name}.tilebc")));
        if let Err(err) = run(&mut command) {
            if err.kind() == io::ErrorKind::NotFound && configured.is_none() {
                eprintln!("SKIP block_radix_sort: set CUTILE_TILE_TRANSLATE to a CUDA Tile IR 13.5 cuda-tile-translate");
                return Ok(None);
            }
            return Err(err.into());
        }
    }

    let fatbin = dir.join("block_sort.fatbin");
    run(Command::new(caps.tileiras.with_file_name("nvcc"))
        .args(["-std=c++17", "-O3", "-rdc=true", "-fatbin", "-gencode"])
        .arg(format!("arch=compute_{sm},code=lto_{sm}"))
        .arg("-I")
        .arg(dir)
        .arg(sources.join("block_sort.cu"))
        .arg("-o")
        .arg(&fatbin))?;

    let library = dir.join("block_sort.tilelib");
    run(Command::new(&caps.tileiras)
        .args(["--preview-create-tile-lib", "--preview-interface"])
        .arg(dir.join("interface.tilebc"))
        .arg("--preview-implementation")
        .arg(dir.join("implementation.tilebc"))
        .arg("--preview-implementation")
        .arg(fatbin)
        .arg("-o")
        .arg(&library))?;
    Ok(Some(TileLibrarySpec::new(library)))
}
