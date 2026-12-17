#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end GPU synchronization bug/fix regression runner for Lean 4 `#[verify]`.

Compiles every real Rust kernel pair (`fixed.rs` vs. `bad.rs`) and standalone bug
probe under `oxide-proofs-preview/sync-bugs/` through `rustc_codegen_cuda` (`1.100.1`),
`mir-importer`, `mem2reg`, `lean-exporter`, and the Lean 4 `CudaOxide` kernel
type-checker (`CUDA_OXIDE_EMIT_NVVM_IR=1`, `CUDA_OXIDE_NO_LEAN_CACHE=1`), requiring
zero CUDA toolkit or GPU hardware on CI runners.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
CUDA_OXIDE_DIR = SCRIPT_DIR.parent
SYNC_BUGS_DIR = SCRIPT_DIR / "sync-bugs"

# Expected pair outcomes:
# - "caught":  `fixed.rs` MUST pass Lean 4 (`[lean-verifier] Verified kernel`), `bad.rs` MUST fail.
# - "refused": Both `fixed.rs` and `bad.rs` MUST fail closed (unmodeled op or intentional `ptx_asm!` ban).
# - "missed":  Temporary tracking bucket ONLY while closing soundness gaps (`fixed` & `bad` both pass).
EXPECTED_PAIRS: dict[str, str] = {
    # Category 1: TMA Load & Stage Handoffs (7 pairs)
    "bulk-copy-issued-by-every-thread": "caught",
    "tma-expect-tx-without-arrive": "caught",
    "tma-cta-barrier-precedes-single-warp-wait": "caught",
    "tma-stage-refilled-before-consumer-warps-drain": "caught",
    "tma-buffer-reuse-without-consumer-proxy-fence": "caught",
    "producer-tail-starts-on-the-sentinel-stage": "caught",
    "load-warp-skips-source-tile-epilogue-still-waits": "caught",
    # Category 2: mbarrier Setup, Parity & Election (5 pairs)
    "prefix-scan-reuses-warp-sums-without-iteration-barrier": "caught",
    "mbarrier-reinitialized-without-inval": "caught",
    "single-slot-barrier-completes-twice-before-its-waiter-polls": "caught",
    "mbarrier-init-under-elect-in-every-warp": "caught",
    "elect-one-around-internally-electing-bulk-copy": "caught",
    # Category 3: Multi-Block Clusters & Multicast TMA (10 pairs)
    "tmem-pair-alloc-before-cluster-rendezvous": "caught",
    "cta-exits-while-peer-reads-its-dsmem": "caught",
    "cluster-wait-only-in-leader-warp-before-dsmem-store": "caught",
    "dsmem-ring-signals-wrong-peer": "refused",
    "relaxed-cluster-arrive-publishes-smem": "caught",
    "cta-pair-barrier-counts-whole-cluster": "caught",
    "multicast-init-published-with-cta-barrier-only": "caught",
    "multicast-peer-mbarrier-never-initialized": "caught",
    "multicast-smem-consumed-without-local-wait": "caught",
    "multicast-commit-mask-names-absent-peer-cta": "caught",
    # Category 4: Blackwell TMEM & tcgen05 Lifecycle (11 portable pairs)
    "tcgen05-cp-drained-after-wait-st-only": "caught",
    "tmem-dealloc-under-elect-one": "caught",
    "tma-refills-mma-operands-without-commit-wait": "caught",
    "tmem-dealloc-from-every-epilogue-warp": "caught",
    "tmem-dealloc-without-teardown-sync": "caught",
    "tmem-load-without-wait": "caught",
    "tmem-load-wait-only-on-first-subtile": "caught",
    "tmem-release-arrive-before-alloc-phase-observed": "refused",
    "tmem-load-partly-consumed-by-store-before-release": "caught",
    "tmem-overwritten-while-other-warpgroup-loads": "caught",
    "tmem-seed-store-without-cta-sync-before-mma": "caught",
    # Category 5: Proxy Fences, TMA Stores & cp.async (8 pairs)
    "smem-store-to-tma-without-proxy-fence": "caught",
    "tma-store-proxy-fence-only-in-elected-thread": "caught",
    "tma-store-stage-rewritten-before-bulk-group-read": "caught",
    "cp-async-smem-into-mma-without-proxy-fence": "caught",
    "cp-async-wait-group-leaves-consumed-tile-in-flight": "caught",
    "fence-in-inline-ptx-ok": "refused",
    "tma-reuse-fence-missing-behind-inline-ptx": "refused",
    "tma-reuse-fence-missing-behind-native-prmt": "caught",
    # Category 6: Named Warp Barriers & Grid Sync (4 pairs)
    "warp-group-barriers-skip-cta-wide-tile-fill": "caught",
    "named-barrier-aligned-under-divergent-rendezvous": "caught",
    "tmem-dealloc-teardown-sync-in-sibling-branch": "caught",
    "pdl-bias-read-before-griddepcontrol-wait": "caught",
}

# Standalone calibration & supplementary bug probes:
# True = MUST pass Lean 4 (`calib_fixed`), False = MUST be rejected.
EXPECTED_PROBES: dict[str, bool] = {
    "calib_fixed": True,
    "calib_nowait": False,
    "calib_sync_for_wait": False,
    "calib_parity1": False,
    "control_no_mbarrier_wait": False,
    "probe_wait_after_release": False,
    "control_bad_plain_arrive_instead_of_commit": False,
    "probe_arrive_only": False,
    "probe_nosync": False,
    "probe_lane0_bad": False,
}


def build_library(
    cwd: Path, env: dict[str, str], name: str, suffix: str, *args: str
) -> tuple[Path, list[Path]]:
    """Return the requested library and the directories rustc needs for its dependencies."""
    output = subprocess.check_output(
        ["cargo", "build", "--quiet", "--message-format=json-render-diagnostics", *args],
        cwd=cwd,
        env=env,
        text=True,
    )
    libraries = []
    dep_dirs = set()
    for line in output.splitlines():
        if not line.startswith("{"):
            continue
        message = json.loads(line)
        if message.get("reason") != "compiler-artifact":
            continue
        for filename in message["filenames"]:
            path = Path(filename)
            if message["target"]["name"] == name:
                if path.suffix == suffix:
                    libraries.append(path)
            elif path.suffix in {".rlib", ".so", ".dylib", ".dll"}:
                # Cargo 1.100 can place each dependency in a separate directory.
                dep_dirs.add(path.parent)
    if len(libraries) != 1:
        raise RuntimeError(f"Expected one {name} {suffix} artifact, found {libraries}")
    return libraries[0], sorted(dep_dirs)


def build_compiler_and_device_deps(
    work_root: Path,
) -> tuple[Path, list[Path], Path, dict[str, str]]:
    """Build `CudaOxide` `.olean`s, `librustc_codegen_cuda.so`, and release `cuda-device`."""
    env = os.environ.copy()
    env.pop("CARGO_TARGET_DIR", None)
    env.pop("RUSTFLAGS", None)
    elan_bin = Path.home() / ".elan" / "bin"
    if elan_bin.is_dir():
        env["PATH"] = f"{elan_bin}{os.pathsep}{env.get('PATH', '')}"

    sysroot = subprocess.check_output(
        ["rustc", "--print", "sysroot"], cwd=CUDA_OXIDE_DIR, env=env, text=True
    ).strip()
    lib_dir = str(Path(sysroot) / "lib")
    env["LIBRARY_PATH"] = f"{lib_dir}{os.pathsep}{env.get('LIBRARY_PATH', '')}".rstrip(os.pathsep)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}{os.pathsep}{env.get('LD_LIBRARY_PATH', '')}".rstrip(
        os.pathsep
    )

    subprocess.run(["lake", "build"], cwd=SCRIPT_DIR, env=env, check=True)

    backend_dir = CUDA_OXIDE_DIR / "crates" / "rustc-codegen-cuda"
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if os.name == "nt" else ".so")
    backend_so, _ = build_library(backend_dir, env, "rustc_codegen_cuda", ext)

    dev_target = work_root / "device-deps"
    dev_env = env.copy()
    dev_env["RUSTC_BOOTSTRAP"] = "1"
    dev_env["RUSTFLAGS"] = (
        "-Zmir-enable-passes=-JumpThreading -Zalways-encode-mir -Csymbol-mangling-version=v0"
    )
    cdev_rlib, dep_dirs = build_library(
        CUDA_OXIDE_DIR,
        dev_env,
        "cuda_device",
        ".rlib",
        "--release",
        "-p",
        "cuda-device",
        "--target-dir",
        str(dev_target),
    )
    return backend_so, dep_dirs, cdev_rlib, env


def compile_one_kernel(
    rs_file: Path,
    crate_tag: str,
    backend_so: Path,
    dep_dirs: list[Path],
    cdev_rlib: Path,
    base_env: dict[str, str],
) -> tuple[bool, str]:
    """Compile a single `.rs` kernel module and return `(verified_ok, diagnostic_snippet)`."""
    with tempfile.TemporaryDirectory(prefix=f"sync_bug_{crate_tag}_") as tmp:
        env = base_env.copy()
        env["RUSTC_BOOTSTRAP"] = "1"
        env["CUDA_OXIDE_EMIT_NVVM_IR"] = "1"
        env["CUDA_OXIDE_TARGET"] = "sm_100a"
        env["CUDA_OXIDE_PTX_DIR"] = tmp
        env["CUDA_OXIDE_LEAN_DIR"] = str(SCRIPT_DIR)
        env["CUDA_OXIDE_REQUIRE_LEAN"] = "1"
        env["CUDA_OXIDE_NO_LEAN_CACHE"] = "1"
        cmd = [
            "rustc",
            "--edition=2024",
            "--crate-type=lib",
            f"--crate-name={crate_tag}",
            "-C",
            "opt-level=3",
            "-C",
            "panic=abort",
            "-Z",
            f"codegen-backend={backend_so}",
            "-Zmir-enable-passes=-JumpThreading",
            "-Zalways-encode-mir",
            "-Csymbol-mangling-version=v0",
            *(f"-Ldependency={directory}" for directory in dep_dirs),
            "--extern",
            f"cuda_device={cdev_rlib}",
            str(rs_file),
            "--out-dir",
            tmp,
        ]
        proc = subprocess.run(cmd, cwd=CUDA_OXIDE_DIR, env=env, text=True, capture_output=True)
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        ok = proc.returncode == 0 and "[lean-verifier] Verified kernel" in combined
        first_err = next(
            (ln.strip() for ln in combined.splitlines() if "error" in ln.lower()),
            combined[:160],
        )
        return ok, first_err


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Print full pair/probe scorecard without failing on pending unlocks.",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Substring filter on pair or probe name for fast iteration.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(2, os.cpu_count() or 1),
        help="Concurrent kernel compilations (default: min(2, cpu_count) to stay < 9 GiB RSS on 16 GB CI runners).",
    )
    parser.add_argument("--json-out", default="", help="Optional path to write JSON results.")
    args = parser.parse_args()

    t0 = time.monotonic()
    cache_root = Path(tempfile.gettempdir()) / "cuda-oxide-sync-bugs-deps"
    cache_root.mkdir(parents=True, exist_ok=True)
    backend_so, dep_dirs, cdev_rlib, base_env = build_compiler_and_device_deps(cache_root)

    tasks: list[tuple[str, str, Path]] = []
    for pair in sorted(EXPECTED_PAIRS):
        if args.filter and args.filter not in pair:
            continue
        pdir = SYNC_BUGS_DIR / "pairs" / pair
        for var in ("fixed", "bad"):
            f = pdir / f"{var}.rs"
            if not f.is_file():
                raise FileNotFoundError(f"Missing corpus file: {f}")
            tasks.append(("pair", f"{pair}/{var}", f))

    for probe in sorted(EXPECTED_PROBES):
        if args.filter and args.filter not in probe:
            continue
        f = SYNC_BUGS_DIR / "probes" / f"{probe}.rs"
        if not f.is_file():
            raise FileNotFoundError(f"Missing probe file: {f}")
        tasks.append(("probe", probe, f))

    results: dict[str, tuple[bool, str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = {
            pool.submit(
                compile_one_kernel,
                rs_file,
                f"sb_{idx}",
                backend_so,
                dep_dirs,
                cdev_rlib,
                base_env,
            ): (kind, key)
            for idx, (kind, key, rs_file) in enumerate(tasks)
        }
        for fut in as_completed(futs):
            _, key = futs[fut]
            results[key] = fut.result()

    caught, missed, refused, broken_fix = 0, 0, 0, 0
    failures: list[str] = []
    report_rows: list[dict[str, object]] = []

    for pair, want in sorted(EXPECTED_PAIRS.items()):
        if args.filter and args.filter not in pair:
            continue
        f_ok, f_msg = results[f"{pair}/fixed"]
        b_ok, b_msg = results[f"{pair}/bad"]
        if f_ok and not b_ok:
            actual = "caught"
            caught += 1
        elif f_ok and b_ok:
            actual = "missed"
            missed += 1
        elif not f_ok and not b_ok:
            actual = "refused"
            refused += 1
        else:
            actual = "inverted_bad_only"
            broken_fix += 1
        report_rows.append(
            {
                "kind": "pair",
                "name": pair,
                "expected": want,
                "actual": actual,
                "fixed_ok": f_ok,
                "bad_ok": b_ok,
                "fixed_msg": f_msg,
                "bad_msg": b_msg,
            }
        )
        print(f"PAIR  {pair:54s} | actual={actual:8s} (want={want:7s})")
        if actual != want:
            failures.append(
                f"PAIR {pair}: expected `{want}`, got `{actual}`\n"
                f"  fixed ({f_ok}): {f_msg}\n"
                f"  bad   ({b_ok}): {b_msg}"
            )

    probes_caught = 0
    probes_total_bad = 0
    for probe, want_ok in sorted(EXPECTED_PROBES.items()):
        if args.filter and args.filter not in probe:
            continue
        ok, msg = results[probe]
        if not want_ok:
            probes_total_bad += 1
            if not ok:
                probes_caught += 1
        report_rows.append(
            {"kind": "probe", "name": probe, "expected_ok": want_ok, "actual_ok": ok, "msg": msg}
        )
        status = "PASS" if ok == want_ok else "MISMATCH"
        print(f"PROBE {probe:54s} | ok={str(ok):5s} (want={str(want_ok):5s}) [{status}]")
        if ok != want_ok:
            failures.append(f"PROBE {probe}: expected ok={want_ok}, got ok={ok} ({msg})")

    elapsed = time.monotonic() - t0
    print(
        f"\nSync Bug Summary ({elapsed:.1f}s): "
        f"Pairs -> Caught={caught}, Missed={missed}, Refused={refused}, Inverted={broken_fix} | "
        f"Broken Probes Caught={probes_caught}/{probes_total_bad}"
    )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report_rows, indent=2) + "\n")

    if failures and not args.report_only:
        print(f"\nFAILED ({len(failures)} mismatch(es)):", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
