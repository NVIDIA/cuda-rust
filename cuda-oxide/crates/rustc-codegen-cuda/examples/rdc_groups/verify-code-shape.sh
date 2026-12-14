#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# RDC mode links only the crates that a device call connects. After an RDC
# build (CUDA_OXIDE_RDC=1) the linked image of this example must hold the
# kernel `run` with no open call (rdc_groups calls left-lib and right-lib,
# and both call math-lib: one group of four crates) and must not hold the
# kernel `offset` (other-kernels calls no other crate, so it stays its own
# module). It must also keep `rdc_groups_exported_shift` of math-lib, a
# `#[device(export_name = "...")]` function that no kernel calls, as a
# `.visible .func`: code outside the program may call an export.
#
# A whole-program build makes no linked image. There is then nothing to
# check, and the script says so and passes.
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
ptx="${1:-$root/rdc_groups.linked.ptx}"

if [[ ! -f "$ptx" ]]; then
  echo "rdc_groups linked image shape: no linked image (not an RDC build), nothing to check"
  exit 0
fi

if ! grep -Eq '\.entry[[:space:]]+run\(' "$ptx"; then
  echo "the linked image has no entry \`run\`: $ptx" >&2
  exit 1
fi

if grep -Eq '\.entry[[:space:]]+offset\(' "$ptx"; then
  echo "the linked image has the entry \`offset\` of other-kernels, which no device call connects to the other crates: $ptx" >&2
  exit 1
fi

if grep -Eq '^\.extern[[:space:]]+\.func' "$ptx"; then
  echo "the linked image has an open call: $ptx" >&2
  grep -E '^\.extern[[:space:]]+\.func' "$ptx" >&2
  exit 1
fi

if ! grep -Eq '^\.visible[[:space:]]+\.func.*[[:space:]]rdc_groups_exported_shift\(' "$ptx"; then
  echo "the linked image has no \`.visible .func rdc_groups_exported_shift\`, the exported device function of math-lib: $ptx" >&2
  exit 1
fi

echo "rdc_groups linked image shape: PASS"
