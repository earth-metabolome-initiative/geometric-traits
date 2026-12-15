//! Fuzz harness for weighted crossings and crossing-minimal positions.

#![no_main]

use arbitrary::Unstructured;
use geometric_traits::test_utils::{
    check_crossing_minimal_position_invariants, FuzzCrossingMinimalPositionCase,
};
use libfuzzer_sys::fuzz_target;

// `arbitrary`, not `arbitrary_take_rest`, so crash files replay in tests
fuzz_target!(|bytes: &[u8]| {
    let Ok(case) = Unstructured::new(bytes).arbitrary::<FuzzCrossingMinimalPositionCase>() else {
        return;
    };
    check_crossing_minimal_position_invariants(&case);
});
