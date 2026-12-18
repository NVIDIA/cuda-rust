/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Tests for the `LoopInfo` analysis: given a `dialect-mir` region, does it
//! find the natural loops, their header/latch/blocks, and the surrounding
//! preheader / exit / exiting blocks?

mod common;

use common::{
    block, counted_loop, early_exit_counted_loop, empty_func, mir_ctx, multi_latch_counted_loop,
    multiple_exit_counted_loop, nested_counted_loop, ret,
};
use mir_transforms::analyses::loop_info::LoopInfo;
use pliron::graph::dominance::DomInfo;

/// A region with no back-edge has no loops.
#[test]
fn finds_no_loop_in_a_straight_line_function() {
    let mut ctx = mir_ctx();
    let (_module, region) = empty_func(&mut ctx);
    let entry = block(&mut ctx, region, vec![]);
    ret(&mut ctx, entry);

    let mut dom = DomInfo::default();
    let info = {
        let dt = dom.get_dom_tree(&ctx, region);
        LoopInfo::compute(&ctx, region, dt)
    };
    assert!(info.is_empty(), "a straight-line function has no loops");
    assert_eq!(info.loops().len(), 0);
}

/// Relinking the same headers changes their region order without changing
/// their arena indices, back-edges or nesting.
#[test]
fn loops_follow_header_order_in_the_region() {
    let mut ctx = mir_ctx();
    let lp = nested_counted_loop(&mut ctx, 4, 2);
    for (first, second, outer_idx, inner_idx) in [
        (lp.inner_header, lp.outer_header, 1usize, 0usize),
        (lp.outer_header, lp.inner_header, 0usize, 1usize),
    ] {
        first.unlink(&ctx);
        first.insert_before(&ctx, second);
        let mut dom = DomInfo::default();
        let info = LoopInfo::compute(&ctx, lp.region, dom.get_dom_tree(&ctx, lp.region));
        let headers: Vec<_> = info.loops().iter().map(|lp| lp.header).collect();
        assert_eq!(headers, [first, second]);
        assert_eq!(info.top_level(), &[outer_idx]);
        assert_eq!(info.loops()[outer_idx].parent, None);
        assert_eq!(info.loops()[outer_idx].children, vec![inner_idx]);
        assert_eq!(info.loops()[inner_idx].parent, Some(outer_idx));
    }
}

/// The canonical counted loop: one natural loop, header + latch, with the
/// preheader / exit / exiting blocks we built around it.
#[test]
fn finds_a_single_counted_loop() {
    let mut ctx = mir_ctx();
    let lp = counted_loop(&mut ctx, 8);

    let mut dom = DomInfo::default();
    let info = {
        let dt = dom.get_dom_tree(&ctx, lp.region);
        LoopInfo::compute(&ctx, lp.region, dt)
    };

    assert_eq!(info.loops().len(), 1, "exactly one natural loop");
    let id = info
        .innermost_loop(lp.header)
        .expect("the header is in a loop");
    let l = &info.loops()[id];

    // header + latch, flat (no parent, no children).
    assert_eq!(l.header, lp.header);
    assert_eq!(l.latches, vec![lp.latch]);
    assert_eq!(l.blocks.len(), 2);
    assert!(l.blocks.contains(&lp.header) && l.blocks.contains(&lp.latch));
    assert!(l.parent.is_none() && l.children.is_empty());

    // It is a top-level loop.
    assert_eq!(info.top_level(), &[id]);

    // preheader / exit / exiting-block are the ones we built.
    assert_eq!(info.preheader(&ctx, lp.region, id), Some(lp.preheader));
    assert_eq!(info.exit_blocks(&ctx, lp.region, id), vec![lp.exit]);
    assert_eq!(info.exiting_blocks(&ctx, lp.region, id), vec![lp.header]);

    // Body blocks map to this loop; the preheader (outside) does not.
    assert_eq!(info.innermost_loop(lp.latch), Some(id));
    assert_eq!(info.innermost_loop(lp.preheader), None);
}

/// Both `continue` edges targeting the same header are recorded as latches of one loop.
#[test]
fn finds_both_continue_back_edges_as_latches() {
    let mut ctx = mir_ctx();
    let lp = multi_latch_counted_loop(&mut ctx, 4, 1, 1);

    let mut dom = DomInfo::default();
    let info = {
        let dt = dom.get_dom_tree(&ctx, lp.region);
        LoopInfo::compute(&ctx, lp.region, dt)
    };
    assert_eq!(info.loops().len(), 1);
    let id = info.innermost_loop(lp.header).unwrap();
    let l = &info.loops()[id];
    assert_eq!(l.blocks.len(), 4, "header + chooser + two latches");
    assert_eq!(l.latches.len(), 2);
    assert!(l.latches.contains(&lp.continue_latch));
    assert!(l.latches.contains(&lp.normal_latch));
    assert_eq!(info.exiting_blocks(&ctx, lp.region, id), vec![lp.header]);
    assert_eq!(info.exit_blocks(&ctx, lp.region, id), vec![lp.exit]);
}

/// Both the header guard and an internal `break` block are reported as exiting blocks.
#[test]
fn reports_header_and_early_break_as_exiting_blocks() {
    let mut ctx = mir_ctx();
    let lp = early_exit_counted_loop(&mut ctx, 4, 2);

    let mut dom = DomInfo::default();
    let info = {
        let dt = dom.get_dom_tree(&ctx, lp.region);
        LoopInfo::compute(&ctx, lp.region, dt)
    };
    assert_eq!(info.loops().len(), 1);
    let id = info.innermost_loop(lp.header).unwrap();
    let l = &info.loops()[id];
    assert_eq!(l.latches, vec![lp.latch]);

    let exiting = info.exiting_blocks(&ctx, lp.region, id);
    assert_eq!(exiting.len(), 2);
    assert!(exiting.contains(&lp.header));
    assert!(exiting.contains(&lp.body));
    assert_eq!(info.exit_blocks(&ctx, lp.region, id), vec![lp.exit]);
}

/// Exiting blocks inside the loop and exit targets outside the loop both
/// follow their current region order rather than block allocation order.
#[test]
fn reports_all_early_exit_targets() {
    let mut ctx = mir_ctx();
    let lp = multiple_exit_counted_loop(&mut ctx, 4);
    // Relink both an exiting block inside the loop and an exit target outside
    // the loop so neither matches its original arena allocation order.
    lp.check_b.unlink(&ctx);
    lp.check_b.insert_before(&ctx, lp.check_a);
    lp.exit_a.unlink(&ctx);
    lp.exit_a.insert_before(&ctx, lp.normal_exit);

    let mut dom = DomInfo::default();
    let info = {
        let dt = dom.get_dom_tree(&ctx, lp.region);
        LoopInfo::compute(&ctx, lp.region, dt)
    };
    assert_eq!(info.loops().len(), 1);
    let id = info.innermost_loop(lp.header).unwrap();
    let l = &info.loops()[id];
    assert_eq!(l.latches, vec![lp.latch]);

    assert_eq!(
        info.exiting_blocks(&ctx, lp.region, id),
        [lp.header, lp.check_b, lp.check_a]
    );
    assert_eq!(
        info.exit_blocks(&ctx, lp.region, id),
        [lp.exit_a, lp.normal_exit, lp.exit_b]
    );
}
