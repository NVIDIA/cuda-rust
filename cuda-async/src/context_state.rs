/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Borrowing and unwind recovery for the thread-local device context map.
//!
//! Kept independent of CUDA so the lifecycle can be tested without a toolkit.

use std::cell::Cell;

enum ContextState<T> {
    Uninitialized,
    Available(T),
    Borrowed,
}

pub(super) struct ContextCell<T> {
    state: Cell<ContextState<T>>,
}

impl<T> ContextCell<T> {
    pub(super) const fn new() -> Self {
        Self {
            state: Cell::new(ContextState::Uninitialized),
        }
    }

    fn lease(&self) -> ContextLease<'_, T> {
        let lease = ContextLease {
            cell: &self.state,
            state: self.state.replace(ContextState::Borrowed),
        };
        assert!(
            !matches!(lease.state, ContextState::Borrowed),
            "re-entrant access to device context: the thread-local context map is already borrowed"
        );
        lease
    }

    /// Initializes once; a rejected initialization leaves the value untouched.
    /// The initializer is never called when already initialized or borrowed.
    pub(super) fn initialize(&self, init: impl FnOnce() -> T) -> bool {
        let mut lease = self.lease();
        if matches!(lease.state, ContextState::Uninitialized) {
            lease.state = ContextState::Available(init());
            true
        } else {
            false
        }
    }

    /// Lazily initializes, then restores the value after success, error or unwind.
    /// Re-entry panics before either closure runs. Unwinding does not poison the
    /// value or roll back mutations that the callback already made.
    pub(super) fn with<R>(&self, init: impl FnOnce() -> T, f: impl FnOnce(&mut T) -> R) -> R {
        let mut lease = self.lease();
        if matches!(lease.state, ContextState::Uninitialized) {
            lease.state = ContextState::Available(init());
        }
        match &mut lease.state {
            ContextState::Available(value) => f(value),
            _ => unreachable!("context value is initialized and exclusively leased"),
        }
    }
}

struct ContextLease<'a, T> {
    cell: &'a Cell<ContextState<T>>,
    state: ContextState<T>,
}

impl<T> Drop for ContextLease<'_, T> {
    fn drop(&mut self) {
        self.cell.set(std::mem::replace(
            &mut self.state,
            ContextState::Uninitialized,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    fn existing(cell: &ContextCell<HashMap<usize, usize>>) -> HashMap<usize, usize> {
        cell.with(
            || panic!("live map must not be reinitialized"),
            |map| map.clone(),
        )
    }

    fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
        if let Some(message) = payload.downcast_ref::<String>() {
            message.clone()
        } else {
            payload.downcast_ref::<&str>().unwrap().to_string()
        }
    }

    #[test]
    fn lazy_initialization_retains_the_same_map() {
        let cell = ContextCell::new();
        cell.with(HashMap::new, |map| {
            map.insert(3, 17);
        });
        assert_eq!(existing(&cell), HashMap::from([(3, 17)]));
    }

    #[test]
    fn duplicate_initialization_preserves_state_and_skips_initializer() {
        let cell = ContextCell::new();
        assert!(cell.initialize(|| HashMap::from([(3, 17)])));
        assert!(!cell.initialize(|| panic!("must not replace existing state")));
        assert_eq!(existing(&cell), HashMap::from([(3, 17)]));
    }

    #[test]
    fn nested_access_panics_before_initializing_or_running_callback() {
        let cell = ContextCell::new();
        let panic = catch_unwind(AssertUnwindSafe(|| {
            cell.with(
                || HashMap::from([(3, 17)]),
                |_| {
                    cell.with(
                        || panic!("must not initialize on re-entry"),
                        |_| panic!("must not run nested callback"),
                    )
                },
            );
        }))
        .unwrap_err();
        assert!(panic_message(panic).contains("re-entrant access to device context"));
        assert_eq!(existing(&cell), HashMap::from([(3, 17)]));
    }

    #[test]
    fn caught_reentry_keeps_outer_borrow_active() {
        let cell = ContextCell::new();
        cell.with(HashMap::new, |map| {
            map.insert(3, 17);
            // Catching a nested panic must not unlock the outer callback's map.
            for _ in 0..2 {
                let panic =
                    catch_unwind(AssertUnwindSafe(|| cell.with(HashMap::new, |_| ()))).unwrap_err();
                assert!(panic_message(panic).contains("re-entrant access to device context"));
            }
            map.insert(4, 23);
        });
        assert_eq!(existing(&cell), HashMap::from([(3, 17), (4, 23)]));
    }

    #[test]
    fn initialization_during_borrow_panics_and_preserves_map() {
        let cell = ContextCell::new();
        let panic = catch_unwind(AssertUnwindSafe(|| {
            cell.with(
                || HashMap::from([(3, 17)]),
                |_| {
                    cell.initialize(|| panic!("must not initialize during borrow"));
                },
            );
        }))
        .unwrap_err();
        assert!(panic_message(panic).contains("re-entrant access to device context"));
        assert_eq!(existing(&cell), HashMap::from([(3, 17)]));
    }

    #[test]
    fn error_return_preserves_map() {
        let cell = ContextCell::new();
        let result = cell.with(
            || HashMap::from([(3, 17)]),
            |_| Err::<(), _>("lookup failed"),
        );
        assert_eq!(result, Err("lookup failed"));
        assert_eq!(existing(&cell), HashMap::from([(3, 17)]));
    }

    #[test]
    fn callback_panic_restores_map_without_rolling_back_mutations() {
        let cell = ContextCell::new();
        assert!(catch_unwind(AssertUnwindSafe(|| {
            cell.with(HashMap::new, |map| {
                map.insert(3, 17);
                panic!("callback failed");
            });
        }))
        .is_err());
        assert_eq!(existing(&cell), HashMap::from([(3, 17)]));
        cell.with(HashMap::new, |map| {
            map.insert(4, 23);
        });
        assert_eq!(existing(&cell), HashMap::from([(3, 17), (4, 23)]));
    }

    #[test]
    fn initializer_panic_restores_uninitialized_state() {
        let cell = ContextCell::<HashMap<usize, usize>>::new();
        assert!(catch_unwind(AssertUnwindSafe(|| {
            cell.with(|| panic!("initializer failed"), |_| ());
        }))
        .is_err());
        assert!(cell.initialize(|| HashMap::from([(3, 17)])));
        assert_eq!(existing(&cell), HashMap::from([(3, 17)]));
    }

    #[test]
    fn explicit_initializer_panic_can_be_retried() {
        let cell = ContextCell::<HashMap<usize, usize>>::new();
        assert!(catch_unwind(AssertUnwindSafe(|| {
            cell.initialize(|| panic!("initializer failed"));
        }))
        .is_err());
        assert!(cell.initialize(|| HashMap::from([(3, 17)])));
        assert_eq!(existing(&cell), HashMap::from([(3, 17)]));
    }
}
