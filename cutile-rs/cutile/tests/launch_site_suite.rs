/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Per-launch-site resolution tests, isolated in their own test binary.
//!
//! `cache_eviction_invalidates_hot_launch_sites` clears the process-global
//! kernel cache, and the `unsafe` clear contract requires every stream that may
//! run a cached kernel to be quiesced first. `cache_test_lock` only serializes
//! cache-state tests, so while this module shared the `gpu` binary, a test that
//! launched without the lock could have its module unloaded once the cleared
//! site re-resolved. A separate integration-test target gives these tests their
//! own process, where no other test can be launching.

mod common;

#[path = "gpu/launch_site.rs"]
mod launch_site;
