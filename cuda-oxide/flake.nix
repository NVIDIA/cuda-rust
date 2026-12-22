/*
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
*/

{
  description = "Development shell for cuda-oxide";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    crane.url = "github:ipetkov/crane";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      rust-overlay,
      crane,
      ...
    }:
    let
      # Use the same source-backed template for `nix flake init` and #new.
      # Template initialization copies this directory without building it.
      templateSrc = ./nix/templates/default;

      # A Git flake selected with ?dir=cuda-oxide retains the whole repository.
      # self.outPath is only the flake directory; sourceInfo keeps its siblings.
      repositorySrc =
        let
          src = self.sourceInfo.outPath;
        in
        if builtins.pathExists (src + "/cuda-oxide/Cargo.toml") then
          src
        else
          throw "The Oxide flake needs the full cuda-rust tree. Use ./cuda-oxide from a Git checkout, or path:.?dir=cuda-oxide from the repository root.";
    in
    (flake-utils.lib.eachSystem [ "x86_64-linux" "aarch64-linux" ] (
      system:
      let
        overlays = [ (import rust-overlay) ];
        pkgs = import nixpkgs {
          inherit system overlays;
          config = {
            allowUnfree = true;
          };
        };

        # LLVM
        llvmPkgs = pkgs.llvmPackages_22;

        # Pinned Rust toolchain (from rust-toolchain.toml)
        rustToolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;

        # Pinned Lean 4 toolchain (from oxide-proofs-preview/lean-toolchain)
        leanToolchainSpec = pkgs.lib.strings.trim (builtins.readFile ./oxide-proofs-preview/lean-toolchain);
        leanVersion =
          let
            matched = builtins.match "leanprover/lean4:v([0-9]+\\.[0-9]+\\.[0-9]+)" leanToolchainSpec;
          in
          if matched != null then
            builtins.head matched
          else
            throw "Unsupported Lean toolchain '${leanToolchainSpec}' in oxide-proofs-preview/lean-toolchain";

        leanArchives = {
          "4.33.1" = {
            "x86_64-linux" = {
              platform = "linux";
              hash = "sha256-iQr9GFNw+FZmAluIORSrT0szkTb4yWFntpz7Yq7K8jU=";
            };
            "aarch64-linux" = {
              platform = "linux_aarch64";
              hash = "sha256-9zU6iyqHQchFWFI+RQVW+aHEXjyvz1Q5nOaMaiTFXwc=";
            };
          };
        };

        leanArchive =
          leanArchives.${leanVersion}.${system}
            or (throw "Missing Lean ${leanVersion} archive pin for ${system} in cuda-oxide/flake.nix (update leanArchives after bumping oxide-proofs-preview/lean-toolchain)");

        leanToolchain = pkgs.stdenv.mkDerivation {
          pname = "lean4";
          version = leanVersion;

          src = pkgs.fetchurl {
            url = "https://github.com/leanprover/lean4/releases/download/v${leanVersion}/lean-${leanVersion}-${leanArchive.platform}.tar.zst";
            inherit (leanArchive) hash;
          };

          nativeBuildInputs = [
            pkgs.patchelf
            pkgs.zstd
          ];

          dontConfigure = true;
          dontBuild = true;
          # Keep Lean's bundled RUNPATH ($ORIGIN/../lib:$ORIGIN/../lib/lean) intact;
          # rewriting RPATH breaks libleanshared_*.so resolution.
          dontPatchELF = true;
          dontStrip = true;

          installPhase = ''
            runHook preInstall

            mkdir -p "$out/libexec/lean" "$out/bin"
            cp -a . "$out/libexec/lean/"

            dynamic_linker="$(cat "$NIX_CC/nix-support/dynamic-linker")"
            for bin in "$out/libexec/lean/bin"/*; do
              if [ -f "$bin" ] && [ ! -L "$bin" ]; then
                patchelf --set-interpreter "$dynamic_linker" "$bin" 2>/dev/null || true
              fi
            done
            patchShebangs "$out/libexec/lean/bin"

            # Mirror nixpkgs' elan toolchain fixups while keeping Lean's bundled
            # clang / ld.lld / llvm-ar out of the devShell PATH.
            rm -f "$out/libexec/lean/bin/llvm-ar"
            ln -s "${pkgs.stdenv.cc}/bin/ar" "$out/libexec/lean/bin/llvm-ar"

            printf '%s\n' \
              "#!${pkgs.runtimeShell}" \
              "exec \"${pkgs.stdenv.cc}/bin/cc\" \"\$@\" -L\"$out/libexec/lean/lib\"" \
              > "$out/libexec/lean/bin/cc"
            chmod 0755 "$out/libexec/lean/bin/cc"

            mv "$out/libexec/lean/bin/leanc" "$out/libexec/lean/bin/leanc.orig"
            printf '%s\n' \
              "#!${pkgs.runtimeShell}" \
              "LEAN_CC=\"''${LEAN_CC:-${pkgs.stdenv.cc}/bin/cc}\" exec -a \"\$0\" \"$out/libexec/lean/bin/leanc.orig\" \"\$@\" -L\"$out/libexec/lean/lib\"" \
              > "$out/libexec/lean/bin/leanc"
            chmod 0755 "$out/libexec/lean/bin/leanc"

            mv "$out/libexec/lean/bin/lake" "$out/libexec/lean/bin/lake.orig"
            printf '%s\n' \
              "#!${pkgs.runtimeShell}" \
              "LEAN_CC=\"''${LEAN_CC:-$out/libexec/lean/bin/cc}\" exec -a \"\$0\" \"$out/libexec/lean/bin/lake.orig\" \"\$@\"" \
              > "$out/libexec/lean/bin/lake"
            chmod 0755 "$out/libexec/lean/bin/lake"

            for tool in lean lake leanc leanchecker leanir leanmake leantar cadical; do
              if [ -e "$out/libexec/lean/bin/$tool" ]; then
                ln -s "../libexec/lean/bin/$tool" "$out/bin/$tool"
              fi
            done

            runHook postInstall
          '';
        };

        # cuda
        cudaSymlinked = pkgs.symlinkJoin {
          name = "cuda-symlinked";
          paths = with pkgs.cudaPackages_13; [
            cuda_nvcc
            cuda_gdb.bin
            cuda_cudart
            # `cuda_cudart`'s `include/host_config.h` is a thin wrapper that
            # delegates to `include/crt/host_config.h`. nixpkgs ships those
            # `crt/*.h` headers in a separate `cuda_crt` package — without it,
            # plain C/C++ host code (e.g. the cublaslt bench) hits an infinite
            # `#include "crt/host_config.h"` -> `host_config.h` loop.
            cuda_crt
            # CUDA C++ Core Libraries — provides `<nv/target>` etc. that
            # `cuda_fp16.h` and other CTK headers reach into.
            cuda_cccl
            libnvvm
            # The device FFI tools include nvJitLink.h from CUDA_HOME/include.
            libnvjitlink.include
            libnvjitlink.lib
            # cuRAND headers: the shared cuda-bindings crate (cutile-rs) runs
            # bindgen over cuda.h and curand.h, so curand.h is a build input.
            libcurand.include
            # cuBLAS (incl. cuBLASLt) for the gemm_sol/bench/cublaslt_bench.c
            # baseline. Not a runtime dep of cuda-oxide itself; pulled in for
            # the bench tooling. Multi-output package: pick the .so output and
            # the headers explicitly (the default output is just LICENSE/src).
            libcublas.lib
            libcublas.include
          ];
        };

        craneLib = (crane.mkLib pkgs).overrideToolchain rustToolchain;

        cargoOxideCommonArgs = {
          # Keep the shared host crates alongside the Oxide workspace so its
          # sibling path dependencies remain available during Cargo resolution.
          src = repositorySrc;
          # Isolate the lockfile so source edits do not invalidate the deps cache.
          cargoLock = builtins.toFile "Cargo.lock" (builtins.readFile ./Cargo.lock);
          # Both the dependency cache and final package must build from Oxide.
          # Crane's prePatch hook also installs cargoLock here in the dummy tree.
          postUnpack = ''
            sourceRoot="$sourceRoot/cuda-oxide"
          '';
          cargoExtraArgs = "--locked -p cargo-oxide";
          doCheck = false;

          nativeBuildInputs = [
            llvmPkgs.clang
            llvmPkgs.libclang
          ];

          CUDA_HOME = cudaSymlinked;
          LIBCLANG_PATH = "${llvmPkgs.libclang.lib}/lib";
          RUSTC_BOOTSTRAP = "1";
        };

        cargoOxideDeps = craneLib.buildDepsOnly (
          craneLib.crateNameFromCargoToml { cargoToml = ./crates/cargo-oxide/Cargo.toml; }
          // cargoOxideCommonArgs
        );

        new-project = pkgs.writeShellApplication {
          name = "cuda-oxide-new";
          runtimeInputs = [ cargo-oxide ];
          text = ''
            # `cargo oxide new <name> [--async]` takes a single positional
            # project name. Pick the first non-flag argument as the directory
            # to drop the template flake into, so flag ordering (e.g. a leading
            # `--async`) doesn't send the copy to the wrong path.
            project=""
            for arg in "$@"; do
              case "$arg" in
                -*) ;;
                *)
                  project="$arg"
                  break
                  ;;
              esac
            done

            output=$(cargo-oxide new "$@")

            if [ -n "$project" ] && [ -d "$project" ]; then
              cp ${templateSrc}/flake.nix "$project/flake.nix"
              chmod +w "$project/flake.nix"
            fi

            echo "Note: run 'nix develop' inside the project directory before using cargo oxide."
            echo ""
            echo "$output"
          '';
        };

        # Packages the `cargo-oxide` CLI. Known impurity: `cargo oxide run`
        # still builds librustc_codegen_cuda.so on first use and caches it
        # outside the Nix store, so this derivation is not fully pure yet.
        cargo-oxide = craneLib.buildPackage (
          craneLib.crateNameFromCargoToml { cargoToml = ./crates/cargo-oxide/Cargo.toml; }
          // cargoOxideCommonArgs
          // {
            cargoArtifacts = cargoOxideDeps;
          }
        );
      in
      {
        formatter = pkgs.nixfmt;

        packages.cargo-oxide = cargo-oxide;

        apps.default = {
          type = "app";
          program = "${cargo-oxide}/bin/cargo-oxide";
        };

        apps.new = {
          type = "app";
          program = "${new-project}/bin/cuda-oxide-new";
        };

        devShells.default = pkgs.mkShell {
          packages = [
            rustToolchain
            leanToolchain

            pkgs.python312
            pkgs.uv

            llvmPkgs.clang
            llvmPkgs.libclang

            cudaSymlinked

            cargo-oxide
          ];

          # Transitive native deps of librustc_driver / LLVM that rust-lld
          # resolves when linking the rustc_codegen_cuda cdylib (-lffi, -lxml2,
          # -lzstd, -lz). Putting them in buildInputs lets cc-wrapper add the
          # right -L paths via NIX_LDFLAGS.
          buildInputs = with pkgs; [
            libffi
            libxml2
            zstd
            zlib
          ];

          shellHook = ''
            export CUDA_HOME="${cudaSymlinked}"
            export LIBCLANG_PATH="${llvmPkgs.libclang.lib}/lib"
            export RUSTC_BOOTSTRAP="1"

            # Native C++ / zlib runtime libraries needed by PyPI manylinux wheels
            # (`torch`, `nvidia-cutlass-dsl`, `numpy`, `cuda-bindings`) in cute-rs-preview/.venv.
            export LD_LIBRARY_PATH="${
              pkgs.lib.makeLibraryPath [
                pkgs.stdenv.cc.cc.lib
                pkgs.zlib
              ]
            }''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

            # GPU driver setup borrowed from https://github.com/NVlabs/cutile-rs
            # NixOS provides /run/opengl-driver/lib
            if [ -d /run/opengl-driver/lib ]; then
                export LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH"
            else
              # Non-NixOS Linux (Ubuntu, Arch, etc. running Nix)
              # Symlink only the NVIDIA driver into a deterministic per-user
              # directory to avoid host glibc pollution and avoid leaking a new
              # /tmp directory when `nix develop --command` execs a child.
              _nv_drv_dir="''${XDG_RUNTIME_DIR:-/tmp}/cuda-oxide-nvidia-driver-$(id -u)"
              mkdir -p "$_nv_drv_dir"
              rm -f "$_nv_drv_dir"/libcuda.so* "$_nv_drv_dir"/libnvidia-ptxjitcompiler.so* "$_nv_drv_dir"/libnvidia-gpucomp.so*

              for d in /usr/lib/x86_64-linux-gnu \
                       /lib/x86_64-linux-gnu \
                       /usr/lib/aarch64-linux-gnu \
                       /lib/aarch64-linux-gnu \
                       /usr/lib \
                       /usr/lib64; do
                if [ -e "$d/libcuda.so.1" ]; then
                  for lib in "$d"/libcuda.so* "$d"/libnvidia-ptxjitcompiler.so* "$d"/libnvidia-gpucomp.so*; do
                    [ -e "$lib" ] && ln -sf "$lib" "$_nv_drv_dir/"
                  done
                  break
              fi
              done

              if [ -n "$(ls -A "$_nv_drv_dir" 2>/dev/null)" ]; then
                export LD_LIBRARY_PATH="$_nv_drv_dir:$LD_LIBRARY_PATH"
              else
                rmdir "$_nv_drv_dir" 2>/dev/null || true
              fi
            fi

            echo "🦀 cuda-oxide dev environment loaded"
            echo " ✓ CUDA   $(nvcc    --version | grep 'release'      | awk '{print $6}' | cut -c 2-)"
            echo " ✓ Rust   $(rustc   --version |                       awk '{print $2}')"
            echo " ✓ Lean   $(lean    --version |                       awk '{print $3}' | tr -d ',')"
            echo " ✓ Python $(python3 --version |                       awk '{print $2}')"
          '';
        };
      }
    ))
    // {
      templates.default = {
        path = templateSrc;
        description = "Reproducible CUDA + Rust dev environment for cuda-oxide projects";
      };
    };
}
