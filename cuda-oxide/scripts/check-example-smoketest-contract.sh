#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Verify the example classification assumptions, WGMMA verdicts, and full-debug
# route in scripts/smoketest.sh. Most classification failures are otherwise only
# discoverable by running the suite on a GPU:
#
#   1. Every name in a *_EXAMPLES array is a real example directory.  These
#      arrays drive classify(), so a typo or a renamed example does not fail
#      loudly -- the entry simply matches nothing and the example silently
#      falls through to the `standard` category and the wrong verdict rules.
#
#   2. No example is claimed by two category arrays.  classify() returns the
#      first category that matches, so a second claim is not a conflict it can
#      report -- it is silently ignored, taking the example's arch gate and
#      verdict rules with it.  Listing `wgmma` in TCGEN05_EXAMPLES, say, gates
#      a Hopper example on Blackwell and both existing guards still pass.
#
#   3. Every `standard` example can actually report success.  That category's
#      verdict requires a SUCCESS/PASS/Complete marker in the output, and an
#      example that verifies its results but never prints one is reported as
#      `FAIL (no success marker)`.  That is a false failure, and it has landed
#      before: 981b9eb0 had to add a marker to disjoint_from_raw_parts after
#      #670 (the new example) and #665 (stricter verdicts) merged in one batch.
#
#   4. The full-debug census stays on the direct LLVM build route, explicitly
#      requests device debug, runs permanent debug-info contracts, and cannot
#      accidentally inherit the optimized shape/libNVVM gates it was created
#      to separate from.
#
# None of these need a GPU, and none is reachable from the compile-only CI
# lane, which collapses every category into verdict_compile.
#
# Run this after adding an example or editing a *_EXAMPLES array.
set -euo pipefail

export LC_ALL=C

cd "$(dirname "$0")/.."

SMOKETEST=scripts/smoketest.sh
EXAMPLES_ROOT=crates/rustc-codegen-cuda/examples

if ! command -v python3 >/dev/null 2>&1; then
    echo "error: python3 is required to verify the smoketest example contract" >&2
    echo "       refusing to report success from a check that cannot run" >&2
    exit 1
fi

if python3 -c '
import sys
if sys.version_info < (3, 11):
    print(
        f"error: Python 3.11 or newer is required (found {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}) for stdlib tomllib",
        file=sys.stderr,
    )
    raise SystemExit(3)
'; then
    :
else
    rc=$?
    if [ "${rc}" -ne 3 ]; then
        echo "error: failed to run python3 3.11+ version check (exit ${rc})" >&2
    fi
    echo "       refusing to report success from a check that cannot run" >&2
    exit 1
fi

test -s "${SMOKETEST}"

# The marker and skip patterns below duplicate verdict_standard's greps.  Pin
# that coupling: if the verdict changes its patterns, this guard is stale and
# must say so rather than keep checking the old contract.
if ! grep -Fq "'SUCCESS|PASS|Complete'" "${SMOKETEST}"; then
    echo "error: ${SMOKETEST} no longer greps 'SUCCESS|PASS|Complete' for success" >&2
    echo "       verdict_standard's contract changed; update this guard" >&2
    exit 1
fi
if ! grep -Fq "'^[[:space:]]*(skipping:|pass \\(skipped\\))'" "${SMOKETEST}"; then
    echo "error: ${SMOKETEST} no longer greps the skip declaration this guard expects" >&2
    echo "       verdict_standard's contract changed; update this guard" >&2
    exit 1
fi

python3 - "${SMOKETEST}" "${EXAMPLES_ROOT}" <<'PY'
import glob
import os
import re
import pathlib
import subprocess
import sys
import tempfile
import tomllib

smoketest, examples_root = sys.argv[1], sys.argv[2]
source = open(smoketest, encoding="utf-8").read()

# Exercise the real verdict with controlled logs/artifacts, without a toolkit
# or GPU. A fallback message must not hide a failed run or missing/empty PTX.
with tempfile.TemporaryDirectory(prefix="smoketest-wgmma-") as temp:
    root = pathlib.Path(temp)
    functions = []
    for name in ("ptxas_verify", "grep_failure_markers", "verdict_wgmma"):
        match = re.search(rf"^{name}\(\) \{{\n.*?^\}}", source, re.M | re.S)
        if match is None:
            sys.exit(f"parse self-test failed: could not isolate {name}")
        functions.append(match.group())
    harness = root / "verdict.sh"
    harness.write_text("set -uo pipefail\n" + "\n".join(functions) + '''
PTXAS_BIN="$1"
PTXAS_NOTE=""
verdict_wgmma wgmma "$2" "$3"
''')
    ptx = root / "crates/rustc-codegen-cuda/examples/wgmma/wgmma.ptx"
    ptx.parent.mkdir(parents=True)
    assembler = root / "ptxas"
    assembler.write_text('''#!/usr/bin/env bash
[[ "$*" == "-arch=sm_90a crates/rustc-codegen-cuda/examples/wgmma/wgmma.ptx -o /dev/null" ]] || exit 99
case "$SMOKETEST_TEST_PTXAS" in
    ok) exit 0 ;;
    old) echo "ptxas fatal : Unsupported .version 8.0"; exit 1 ;;
    reject) echo "ptxas fatal : syntax error"; exit 1 ;;
    *) exit 99 ;;
esac
''')
    assembler.chmod(0o755)
    log = root / "wgmma.log"
    fallback = "WGMMA is Hopper-only (sm_90).\nChecking loose PTX artifact: wgmma.ptx\n"
    valid_ptx = ".version 8.0\n.target sm_90a\n.address_size 64\n"
    cases = [
        # name, cargo status, PTX contents, log, ptxas mode, verdict status
        ("failed run without PTX", 1, None, fallback, "ok", 1),
        ("failed run with stale PTX", 1, valid_ptx, fallback, "ok", 1),
        ("signal termination", 139, valid_ptx, fallback, "ok", 1),
        ("missing PTX", 0, None, fallback, "ok", 1),
        ("empty PTX", 0, "", fallback, "ok", 1),
        ("missing PTX without ptxas", 0, None, fallback, "missing", 1),
        ("valid PTX", 0, valid_ptx, fallback, "ok", 0),
        ("valid PTX without ptxas", 0, valid_ptx, fallback, "missing", 0),
        ("valid PTX with old ptxas", 0, valid_ptx, fallback, "old", 0),
        ("ptxas rejection", 0, valid_ptx, fallback, "reject", 1),
        ("expected non-Hopper load failure", 0, valid_ptx, fallback +
         'PTX load failed (expected on non-Hopper): DriverError(1, "invalid argument")\n', "ok", 0),
        ("successful execution", 0, None, "SUCCESS\n", "ok", 0),
        ("execution with failure marker", 0, None, "FAIL: verification\nSUCCESS\n", "ok", 1),
    ]
    for name, status, artifact, output, mode, expected in cases:
        ptx.unlink(missing_ok=True)
        if artifact is not None:
            ptx.write_text(artifact)
        log.write_text(output)
        env = dict(os.environ, SMOKETEST_TEST_PTXAS=mode)
        result = subprocess.run(
            ["bash", str(harness), "" if mode == "missing" else str(assembler),
             str(log), str(status)],
            cwd=root, env=env, capture_output=True, text=True,
        )
        marker = "PASS (" if expected == 0 else "FAIL ("
        if result.returncode != expected or not result.stdout.startswith(marker):
            sys.exit(f"WGMMA verdict failed for {name}: "
                     f"{result.returncode}, {result.stdout!r}, {result.stderr!r}")

    # The original false PASS also made the whole suite exit 0. Exercise the
    # runner and summary in an isolated checkout with only external tools faked.
    simt = root / "cuda-oxide"
    (simt / "scripts").mkdir(parents=True)
    script = simt / "scripts/smoketest.sh"
    script.write_text(source)
    (root / "Cargo.toml").touch()
    example = simt / "crates/rustc-codegen-cuda/examples/wgmma"
    example.mkdir(parents=True)
    (example / "Cargo.toml").touch()
    bin_dir = root / "bin"
    bin_dir.mkdir()
    mocks = {
        "nvidia-smi": '#!/usr/bin/env bash\necho "Mock RTX 5060 Ti, 12.0"\n',
        "cargo": '''#!/usr/bin/env bash
case "$*" in
    "oxide --help"|"oxide setup") exit 0 ;;
    "oxide __debug-policy") echo unset; exit 0 ;;
    "oxide run wgmma")
        echo 'WGMMA is Hopper-only (sm_90).'
        echo 'Checking loose PTX artifact: wgmma.ptx'
        echo 'Error: loose PTX artifact not found' >&2
        exit 1 ;;
    *) exit 99 ;;
esac
''',
    }
    for name, contents in mocks.items():
        tool = bin_dir / name
        tool.write_text(contents)
        tool.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
               CUDA_OXIDE_PTXAS=str(assembler), CUDA_OXIDE_BACKEND="mock-backend.so",
               SMOKETEST_LOG_DIR=str(root / "logs"), CARGO_TARGET_DIR=str(root / "target"))
    result = subprocess.run(
        ["bash", str(script), "--only", "^wgmma$", "--no-color"],
        cwd=root, env=env, capture_output=True, text=True,
    )
    if (result.returncode != 1 or "FAIL (wgmma, exit=1)" not in result.stdout
            or not re.search(r"^Pass:\s+0 / 1$", result.stdout, re.M)
            or not re.search(r"^Fail:\s+1 / 1$", result.stdout, re.M)):
        sys.exit(f"WGMMA runner accepted a failed example: "
                 f"{result.returncode}, {result.stdout!r}, {result.stderr!r}")
    print(f"OK: {len(cases)} WGMMA verdict cases and failed-run summary/exit status.")

    # On R100 (compute capability 10.7), NVVM_VERIFY_EXAMPLES with a
    # verify-code-shape.sh gate must run `cargo oxide build <ex>` without
    # passing the NVVM-only `sm_107` target into the NVPTX prebuild, while
    # keeping `--arch=sm_107` for `emit-ltoir` (NVBug 7084024).
    for ex_name in ("kernel_reference_validity", "promoted_ref_return"):
        ex_dir = simt / f"crates/rustc-codegen-cuda/examples/{ex_name}"
        ex_dir.mkdir(parents=True, exist_ok=True)
        (ex_dir / "Cargo.toml").touch()
        shape = ex_dir / "verify-code-shape.sh"
        shape.write_text("#!/usr/bin/env bash\ntest -s \"$(dirname \"$0\")/" + ex_name + ".ptx\"\n")
        shape.chmod(0o755)
    (bin_dir / "nvidia-smi").write_text('#!/usr/bin/env bash\necho "NVIDIA Graphics Device, 10.7"\n')
    (bin_dir / "cargo").write_text('''#!/usr/bin/env bash
case "$*" in
    "oxide --help"|"oxide setup") exit 0 ;;
    "oxide __debug-policy") echo unset; exit 0 ;;
    "oxide build kernel_reference_validity"|"oxide build promoted_ref_return")
        ex="$3"
        printf '.version 8.0\n.target sm_80\n.address_size 64\n' > "crates/rustc-codegen-cuda/examples/${ex}/${ex}.ptx"
        exit 0 ;;
    "oxide emit-ltoir kernel_reference_validity --arch=sm_107"|"oxide emit-ltoir promoted_ref_return --arch=sm_107")
        ex="$3"
        rm -f "crates/rustc-codegen-cuda/examples/${ex}/${ex}.ptx"
        printf '; ModuleID = %s\n' "${ex}" > "crates/rustc-codegen-cuda/examples/${ex}/${ex}.ll"
        printf 'ltoir' > "crates/rustc-codegen-cuda/examples/${ex}/${ex}.ltoir"
        exit 0 ;;
    *)
        echo "unexpected cargo invocation: $*" >&2
        exit 99 ;;
esac
''')
    r100_result = subprocess.run(
        ["bash", str(script), "--compile-only", "--only", "^(kernel_reference_validity|promoted_ref_return)$", "--no-color"],
        cwd=root, env=env, capture_output=True, text=True,
    )
    if (r100_result.returncode != 0
            or not re.search(r"^Pass:\s+2 / 2$", r100_result.stdout, re.M)
            or not re.search(r"^Fail:\s+0 / 2$", r100_result.stdout, re.M)):
        sys.exit(f"R100 compile-only NVVM code-shape prebuild failed: "
                 f"{r100_result.returncode}, {r100_result.stdout!r}, {r100_result.stderr!r}")
    print("OK: R100 (sm_107) compile-only NVVM code-shape prebuild omits --arch on build and passes --arch=sm_107 to emit-ltoir.")

    # On GB10 (compute capability 12.1), blackwell-mma examples must run via
    # `cargo oxide run <ex>` without forcing `--arch=sm_120a`, so cargo-oxide's
    # detected `sm_121a` hint reaches the backend and the module JIT-loads on
    # `sm_121` instead of failing with DriverError 218 (NVBug 7101256).
    gb10_ex = simt / "crates/rustc-codegen-cuda/examples/mma_mxf8f6f4"
    gb10_ex.mkdir(parents=True, exist_ok=True)
    (gb10_ex / "Cargo.toml").touch()
    (bin_dir / "nvidia-smi").write_text('#!/usr/bin/env bash\necho "NVIDIA GB10, 12.1"\n')
    (bin_dir / "cargo").write_text('''#!/usr/bin/env bash
case "$*" in
    "oxide --help"|"oxide setup") exit 0 ;;
    "oxide __debug-policy") echo unset; exit 0 ;;
    "oxide run mma_mxf8f6f4")
        echo "GPU Compute Capability: sm_121"
        echo "SUCCESS"
        exit 0 ;;
    "oxide build mma_mxf8f6f4")
        printf '.version 8.7\n.target sm_120a\n.address_size 64\n' > "crates/rustc-codegen-cuda/examples/mma_mxf8f6f4/mma_mxf8f6f4.ptx"
        exit 0 ;;
    *)
        echo "unexpected cargo invocation: $*" >&2
        exit 99 ;;
esac
''')
    gb10_assembler = root / "ptxas-gb10"
    gb10_assembler.write_text('''#!/usr/bin/env bash
[[ "$*" == "-arch=sm_120a crates/rustc-codegen-cuda/examples/mma_mxf8f6f4/mma_mxf8f6f4.ptx -o /dev/null" ]] || exit 99
exit 0
''')
    gb10_assembler.chmod(0o755)
    gb10_env = dict(env, CUDA_OXIDE_PTXAS=str(gb10_assembler))
    for extra_flags, mode_label in (([], "runtime"), (["--compile-only"], "compile-only")):
        gb10_result = subprocess.run(
            ["bash", str(script), *extra_flags, "--only", "^mma_mxf8f6f4$", "--no-color"],
            cwd=root, env=gb10_env, capture_output=True, text=True,
        )
        if (gb10_result.returncode != 0
                or not re.search(r"^Pass:\s+1 / 1$", gb10_result.stdout, re.M)
                or not re.search(r"^Fail:\s+0 / 1$", gb10_result.stdout, re.M)):
            sys.exit(f"GB10 {mode_label} blackwell-mma smoketest failed: "
                     f"{gb10_result.returncode}, {gb10_result.stdout!r}, {gb10_result.stderr!r}")
    print("OK: GB10 (sm_121) blackwell-mma runtime and compile-only smoketest omit forced --arch=sm_120a.")

    # When nvcc / nvcc.exe is present, tilelib examples must not silently pass
    # on `skipping: nvcc not found` (NVBug 7216741); genuine skips when no nvcc
    # is installed remain accepted.
    tilelib_functions = []
    for name in ("tilelib_library_written", "grep_failure_markers", "verdict_tilelib"):
        match = re.search(rf"^{name}\(\) \{{\n.*?^\}}", source, re.M | re.S)
        if match is None:
            sys.exit(f"parse self-test failed: could not isolate {name}")
        tilelib_functions.append(match.group())
    tilelib_harness = root / "verdict_tilelib.sh"
    tilelib_harness.write_text("set -uo pipefail\n" + "\n".join(tilelib_functions) + '''
NVCC_BIN="$1"
LTOIR_ARCH="sm_89"
verdict_tilelib tilelib_relu "$2" "$3"
''')
    tilelib_log = root / "tilelib_relu.log"
    descriptions_ok = "Tile library descriptions written to tilelib_relu.tilelib.mlir\n"
    tilelib_cases = [
        ("nvcc skip rejected when nvcc exists", "/cuda/bin/nvcc.exe", 0,
         descriptions_ok + "skipping: nvcc not found\n", 1),
        ("nvcc skip accepted when nvcc absent", "", 0,
         descriptions_ok + "skipping: nvcc not found\n", 0),
        ("gpu mismatch skip accepted with nvcc present", "/cuda/bin/nvcc.exe", 0,
         descriptions_ok + "skipping: the device code targets sm_120, this GPU is sm_89\n", 0),
        ("verified host ABI run", "/cuda/bin/nvcc.exe", 0,
         descriptions_ok + "SUCCESS: 5/5 tile exports verified through the native ABI\n", 0),
        ("missing descriptions marker", "/cuda/bin/nvcc.exe", 0,
         "SUCCESS: 5/5 tile exports verified through the native ABI\n", 1),
    ]
    for name, nvcc_bin, status, output, expected in tilelib_cases:
        tilelib_log.write_text(output)
        tilelib_res = subprocess.run(
            ["bash", str(tilelib_harness), nvcc_bin, str(tilelib_log), str(status)],
            cwd=root, capture_output=True, text=True,
        )
        marker = "PASS (" if expected == 0 else "FAIL ("
        if tilelib_res.returncode != expected or not tilelib_res.stdout.startswith(marker):
            sys.exit(f"tilelib verdict failed for {name}: "
                     f"{tilelib_res.returncode}, {tilelib_res.stdout!r}, {tilelib_res.stderr!r}")
    print(f"OK: {len(tilelib_cases)} tilelib verdict cases (NVBug 7216741).")

    # Compile-only CI builds nvvm_entry_allocas.ll without linked PTX, so test
    # its PTX byte-coverage verifier directly across CUDA 13.5 vector stores,
    # CUDA 13.6 scalar stores, CRLF/comments, and negative controls (NVBug 7349197).
    entry_verifier_src = pathlib.Path(examples_root) / "nvvm_entry_allocas/verify-code-shape.sh"
    entry_dir = root / "nvvm_entry_allocas_check"
    entry_dir.mkdir(parents=True, exist_ok=True)
    entry_verifier = entry_dir / "verify-code-shape.sh"
    entry_verifier.write_bytes(entry_verifier_src.read_bytes())
    entry_verifier.chmod(0o755)
    valid_ll = (
        "define void @branch_scratch() {\n"
        "entry:\n"
        "  %slot = alloca [3 x float], align 4\n"
        "  ret void\n"
        "}\n"
    )
    def make_entry_ptx(call_body: str) -> str:
        return (
            ".version 9.6\n.target sm_107\n.address_size 64\n"
            ".visible .entry branch_scratch() {\n"
            f"{call_body}\n"
            "  ret;\n"
            "}\n"
            ".visible .entry core_zip() {\n"
            "  ret;\n"
            "}\n"
        )
    entry_cases = [
        ("CUDA 13.5 vector store", valid_ll, make_entry_ptx(
            "  {\n"
            "    .param .align 16 .b8 param1[16];\n"
            "    st.param.v4.b32 [param1], {%r1, %r2, %r3, %r4};\n"
            "    call.uni (retval0), _ZN18nvvm_entry_allocas__consumeE, (param0, param1);\n"
            "  }"), 0),
        ("CUDA 13.6 scalar stores + CRLF + comment", valid_ll.replace("\n", "\r\n"), make_entry_ptx(
            "  {\n"
            "    .param .align 16 .b8 param1[16];\n"
            "    st.param::func.b32 [param1], %r20;\n"
            "    st.param::func.b32 [param1+12], %r17;\n"
            "    st.param::func.b32 [param1+8], %r16;\n"
            "    st.param::func.b32 [param1+4], %r15;\n"
            "    call.uni /* comment */ (retval0), _ZN18nvvm_entry_allocas__consumeE, (param0, param1);\n"
            "  }").replace("\n", "\r\n"), 0),
        ("incomplete 12-byte coverage rejected", valid_ll, make_entry_ptx(
            "  {\n"
            "    .param .align 16 .b8 param1[16];\n"
            "    st.param::func.b32 [param1], %r20;\n"
            "    st.param::func.b32 [param1+4], %r15;\n"
            "    st.param::func.b32 [param1+8], %r16;\n"
            "    call.uni (retval0), _ZN18nvvm_entry_allocas__consumeE, (param0, param1);\n"
            "  }"), 1),
        ("duplicate byte store rejected", valid_ll, make_entry_ptx(
            "  {\n"
            "    .param .align 16 .b8 param1[16];\n"
            "    st.param.v4.b32 [param1], {%r1, %r2, %r3, %r4};\n"
            "    st.param::func.b32 [param1+4], %r5;\n"
            "    call.uni (retval0), _ZN18nvvm_entry_allocas__consumeE, (param0, param1);\n"
            "  }"), 1),
        ("wrong parameter slot rejected", valid_ll, make_entry_ptx(
            "  {\n"
            "    .param .align 16 .b8 param1[16];\n"
            "    st.param.v4.b32 [param0], {%r1, %r2, %r3, %r4};\n"
            "    call.uni (retval0), _ZN18nvvm_entry_allocas__consumeE, (param0, param1);\n"
            "  }"), 1),
        ("second incomplete consume call rejected", valid_ll, make_entry_ptx(
            "  {\n"
            "    .param .align 16 .b8 param1[16];\n"
            "    st.param.v4.b32 [param1], {%r1, %r2, %r3, %r4};\n"
            "    call.uni (retval0), _ZN18nvvm_entry_allocas__consumeE, (param0, param1);\n"
            "  }\n"
            "  {\n"
            "    .param .align 16 .b8 param1[16];\n"
            "    st.param::func.b32 [param1], %r1;\n"
            "    call.uni /* inline */ (retval0), _ZN18nvvm_entry_allocas__consumeE, (param0, param1);\n"
            "  }"), 1),
    ]
    for name, ll_text, ptx_text, expected in entry_cases:
        (entry_dir / "nvvm_entry_allocas.ll").write_bytes(ll_text.encode("utf-8"))
        (entry_dir / "nvvm_entry_allocas.ptx").write_bytes(ptx_text.encode("utf-8") + b"\x00")
        entry_res = subprocess.run(
            ["bash", str(entry_verifier)],
            cwd=root, capture_output=True, text=True,
        )
        if (entry_res.returncode == 0) != (expected == 0):
            sys.exit(f"nvvm_entry_allocas verifier failed for {name}: "
                     f"{entry_res.returncode}, {entry_res.stdout!r}, {entry_res.stderr!r}")
    print(f"OK: {len(entry_cases)} nvvm_entry_allocas PTX byte-coverage cases (NVBug 7349197).")

# Exercise the actual CLI/preflight without building or launching an example.
# The Rust parser owns aliases and normalization; this checks that the shell
# trusts its token, honors explicit mode, and refuses a failed/malformed reply.
with tempfile.TemporaryDirectory(prefix="smoketest-debug-policy-") as temp:
    bin_dir = pathlib.Path(temp)
    cargo = bin_dir / "cargo"
    cargo.write_text('''#!/usr/bin/env bash
case "$*" in
    "oxide --help") exit 0 ;;
    "oxide __debug-policy")
        printf '%s\\n' "$SMOKETEST_TEST_POLICY"
        exit "$SMOKETEST_TEST_POLICY_STATUS" ;;
    *) exit 99 ;;
esac
''')
    cargo.chmod(0o755)
    smi = bin_dir / "nvidia-smi"
    smi.write_text("#!/usr/bin/env bash\nexit 1\n")
    smi.chmod(0o755)
    controls = [
        (token, 0, explicit, token != "full" or explicit)
        for token in ("unset", "none", "line-tables", "full", "unrecognized")
        for explicit in (False, True)
    ]
    controls += [
        (token, status, explicit, False)
        for token, status in (("", 0), ("unknown", 0), ("noise\nnone", 0),
                              ("none", 1), ("full", 1), ("", 127))
        for explicit in (False, True)
    ]
    for token, status, explicit, allowed in controls:
        env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                   CUDA_OXIDE_DEBUG="opaque-to-shell",
                   SMOKETEST_TEST_POLICY=token,
                   SMOKETEST_TEST_POLICY_STATUS=str(status),
                   SMOKETEST_LOG_DIR=str(bin_dir / "logs"))
        args = ["bash", smoketest, "--only", "^$", "--no-color"]
        if explicit:
            args.append("--full-debug")
        result = subprocess.run(args, env=env, capture_output=True, text=True)
        reached_selection = "no examples matched the given filters" in result.stderr
        if result.returncode != (1 if allowed else 2) or reached_selection != allowed:
            sys.exit(f"debug-policy preflight failed for {(token, status, explicit)!r}: "
                     f"{result.returncode}, {result.stdout!r}, {result.stderr!r}")

# The full-debug lane exists specifically to avoid conflating a debug-info
# census with the optimized/libNVVM compile-only matrix. Pin that routing
# statically: this guard is fast, needs no toolkit/GPU, and fails if a future
# refactor silently makes --full-debug an alias for --compile-only.
try:
    full_debug_body = source.split("run_full_debug_build() {", 1)[1].split(
        "\n}\n\n# Run cargo oxide", 1
    )[0]
    full_debug_verdict = source.split("verdict_compile() {", 1)[1].split(
        "\n}\n\n# Assert the artifact is full-debug PTX", 1
    )[0]
    full_debug_ptx = source.split("full_debug_ptx_verdict() {", 1)[1].split(
        "\n}\n\n# These direct-LLVM FFI examples", 1
    )[0]
    full_debug_ffi = source.split("full_debug_relocatable_ffi_verdict() {", 1)[1].split(
        "\n}\n\n# The one configured cubin project", 1
    )[0]
    full_debug_cubin = source.split("full_debug_cubin_verdict() {", 1)[1].split(
        "\n}\n\n# ---- Runner", 1
    )[0]
    run_cargo_prefix = source.split("run_cargo() {", 1)[1].split(
        "# Rust `char`", 1
    )[0]
    error_verdict = source.split("verdict_error() {", 1)[1].split(
        "\n}\n\nverdict_tcgen05()", 1
    )[0]
except IndexError:
    sys.exit("parse self-test failed: could not isolate full-debug policy functions")

full_debug_contract = {
    "uses cargo oxide build": 'local -a args=("build" "${ex}" "--device-debug")',
    "dispatches before compile-only special routes": (
        'if [[ ${FULL_DEBUG} -eq 1 ]]; then\n'
        '        run_full_debug_build "${ex}" "${log}" "${cat}"\n'
        '        return'
    ),
    "runs permanent debug-info contracts": 'bash "${debug_info_check}"',
    "runs the debug example's optimization-invariant line contract": (
        'if [[ ${CARGO_EC} -eq 0 && "${ex}" == "debug" ]]; then\n'
        '        if ! bash "${invariant_shape_check}"'
    ),
}
for requirement, needle in full_debug_contract.items():
    haystack = run_cargo_prefix if requirement.startswith("dispatches") else full_debug_body
    if needle not in haystack:
        sys.exit(f"full-debug route contract missing: {requirement}")
if 'local -a args=("emit-ltoir"' in full_debug_body:
    sys.exit("full-debug route contract violated: routed through emit-ltoir/libNVVM")
if 'bash "${shape_check}"' in full_debug_body:
    sys.exit("full-debug route contract violated: runs optimized code-shape checks")
for requirement in (
    '--full-debug)    FULL_DEBUG=1; shift;;',
    'if [[ ${COMPILE_ONLY} -eq 1 && ${FULL_DEBUG} -eq 1 ]]; then',
):
    if requirement not in source:
        sys.exit(f"full-debug CLI contract missing: {requirement}")
if 'local debug_info_check=' not in full_debug_body or source.count('local debug_info_check=') != 1:
    sys.exit("full-debug isolation contract violated: debug-info checks escaped their lane")
for requirement in (
    'full_debug_ptx_verdict "${ex_dir}/${artifact}.ptx" "direct LLVM PTX"',
    'device_ffi_test|mathdx_ffi_test|small_type_ffi_test)',
    'full_debug_relocatable_ffi_verdict',
    '"${ex_dir}/simt/cutile_inter_kernel_simt.ptx"',
    'full_debug_cubin_verdict "${ex_dir}/device/scale_offset_device"',
):
    if requirement not in full_debug_verdict:
        sys.exit(f"full-debug artifact verdict missing: {requirement}")
for requirement in (
    r"\.target[[:space:]]+.*,[[:space:]]*debug",
    r"\.debug_info",
    '[[ -z "${PTXAS_BIN}" ]]',
    'ptxas_verify "${ptx}"',
    '"ptxas gate skipped:"*',
):
    if requirement not in full_debug_ptx:
        sys.exit(f"full-debug PTX assertion missing: {requirement}")
for requirement in (
    'device_ffi_test)',
    'mathdx_ffi_test)',
    'small_type_ffi_test)',
    '"${PTXAS_BIN}" -arch="${arch}" -c',
    "'[.]debug_info'",
    "'[.]debug_line'",
    'DW_TAG_compile_unit',
    'actual_undefined',
    'expected_undefined',
):
    if requirement not in full_debug_ffi:
        sys.exit(f"full-debug relocatable FFI assertion missing: {requirement}")
for requirement in (
    'cuda-oxide-compile-options-v2',
    "'^debug=full$'",
    '[.]debug_info',
    '[.]debug_line',
    'DW_TAG_compile_unit',
    'scale_offset_f32',
):
    if requirement not in full_debug_cubin:
        sys.exit(f"full-debug cubin assertion missing: {requirement}")
zero_exit = 'if [[ ${ec} -eq 0 ]]; then'
generic_success = "if grep -qE 'Device codegen failed|Translation failed|Compilation error|Unsupported construct'"
if zero_exit not in error_verdict or error_verdict.index(zero_exit) > error_verdict.index(generic_success):
    sys.exit("error verdict contract violated: diagnostic text can pass with exit 0")
if not re.search(
    r'\[\[ \$\{FULL_DEBUG\} -eq 0 \]\] && verify_nvvm_in_compile_only', source
):
    sys.exit("full-debug verdict contract missing: libNVVM artifact branch is not excluded")
if "FULL_DEBUG_CONFIGURED_ROUTE_EXAMPLES=(interop_cubin_identity)" not in source:
    sys.exit("full-debug route contract missing: explicit cubin-project accommodation")
if "Full-debug configured route: %d / %d passed" not in source:
    sys.exit("full-debug route contract missing: configured-route summary")

# Same two patterns verdict_standard applies to the run log.
MARKER = re.compile(r"SUCCESS|PASS|Complete")
SKIP = re.compile(r"^[ \t]*(skipping:|pass \(skipped\))", re.IGNORECASE)

lists = re.findall(r"^([A-Z0-9_]+_EXAMPLES)=\(([^)]*)\)", source, re.M)
on_disk = sorted(
    os.path.basename(os.path.dirname(path))
    for path in glob.glob(os.path.join(examples_root, "*", "Cargo.toml"))
)

interop_configs = {}
for path in glob.glob(os.path.join(examples_root, "*", "Cargo.toml")):
    with open(path, "rb") as file:
        manifest = tomllib.load(file)
    cuda_oxide = manifest.get("package", {}).get("metadata", {}).get("cuda-oxide", {})
    device_crates = cuda_oxide.get("device-crates", [])
    if device_crates:
        interop_configs[os.path.basename(os.path.dirname(path))] = device_crates

expected_interop_configs = {
    "cutile_inter_kernel": [
        {"manifest-path": "simt/Cargo.toml", "ptx-dir": "simt"},
    ],
    "interop_cubin_identity": [
        {
            "manifest-path": "device/Cargo.toml",
            "artifact-dir": "device",
            "artifact-name": "scale_offset_device",
            "artifact-kind": "cubin",
            "source-identity": True,
            "bin": "scale-offset-device",
        },
    ],
}
if interop_configs != expected_interop_configs:
    sys.exit(f"full-debug interop artifact map is stale: {interop_configs!r}")

expected_nested_packages = {
    "cutile_inter_kernel": "cutile_inter_kernel_simt",
    "interop_cubin_identity": "interop-cubin-identity-kernels",
}
for project, entries in interop_configs.items():
    nested = os.path.join(examples_root, project, entries[0]["manifest-path"])
    with open(nested, "rb") as file:
        nested_name = tomllib.load(file).get("package", {}).get("name")
    if nested_name != expected_nested_packages[project]:
        sys.exit(
            f"full-debug interop package-name map is stale for {project}: {nested_name!r}"
        )

# Parse self-tests: a guard whose failure mode is "matched nothing" has to
# prove it still reads both inputs before a clean result is believed.
if len(lists) < 9:
    sys.exit(f"parse self-test failed: found {len(lists)} *_EXAMPLES arrays in {smoketest}")
if len(on_disk) < 100:
    sys.exit(f"parse self-test failed: found {len(on_disk)} examples under {examples_root}")

failures = []

known = set(on_disk)
for name, body in lists:
    phantom = [entry for entry in body.split() if entry not in known]
    if phantom:
        failures.append(
            f"{name} names {len(phantom)} example(s) that do not exist: " + " ".join(phantom)
        )

# classify() returns `standard` for anything not claimed by a category array.
# NVVM_VERIFY / NO_LAUNCH / NO_OPT_SHAPE are modifiers, not categories, so
# their members stay `standard` and still need a marker.
CATEGORY_LISTS = (
    "TCGEN05_EXAMPLES",
    "WGMMA_EXAMPLES",
    "BLACKWELL_MMA_EXAMPLES",
    "LTOIR_EXAMPLES",
    "LTOIR_MODERN_EXAMPLES",
    "TILELIB_EXAMPLES",
    "AUTO_NVVM_EXAMPLES",
    "IKET_EXAMPLES",
    "BLACKWELL_COMPILE_EXAMPLES",
    "SM100_COMPILE_EXAMPLES",
    "ERROR_EXAMPLES",
)
by_name = dict(lists)
missing_arrays = [name for name in CATEGORY_LISTS if name not in by_name]
if missing_arrays:
    sys.exit(
        "parse self-test failed: classify() arrays not found in "
        f"{smoketest}: " + " ".join(missing_arrays)
    )

categorised = {
    entry for name in CATEGORY_LISTS for entry in by_name[name].split()
}

# classify() returns the *first* category that claims an example, so an entry
# in two category arrays silently takes whichever loop runs first, and with it
# the wrong compute-capability gate and the wrong verdict rules. Nothing else
# reports that: the phantom check above passes because both names are real
# examples, and the set comprehension here discards the duplicate by
# construction. Uniqueness has to be asserted against the raw lists.
claimed_by = {}
for name in CATEGORY_LISTS:
    for entry in by_name[name].split():
        claimed_by.setdefault(entry, []).append(name)
for entry, names in sorted(claimed_by.items()):
    if len(names) > 1:
        failures.append(
            f"{entry} is claimed by {len(names)} category arrays "
            f"({', '.join(names)}); classify() checks {names[0]} first "
            "and ignores the rest"
        )

unmarked = []
for example in on_disk:
    if example in categorised:
        continue
    pattern = os.path.join(examples_root, example, "src", "**", "*.rs")
    has_marker = False
    for path in glob.glob(pattern, recursive=True):
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lstrip().startswith("//"):
                    continue
                if MARKER.search(line) and not SKIP.search(line):
                    has_marker = True
                    break
        if has_marker:
            break
    if not has_marker:
        unmarked.append(example)

if unmarked:
    failures.append(
        "these `standard` examples print no SUCCESS/PASS/Complete marker, so "
        "smoketest reports FAIL (no success marker):\n  "
        + "\n  ".join(unmarked)
    )

if failures:
    print("error: smoketest example contract violated", file=sys.stderr)
    for failure in failures:
        print(f"  {failure}", file=sys.stderr)
    sys.exit(1)

standard = len(on_disk) - len(categorised)
print(
    f"OK: {len(lists)} *_EXAMPLES arrays name only real examples, no example "
    f"is claimed by two categories, and all {standard} standard examples "
    "print a success marker."
)
PY
