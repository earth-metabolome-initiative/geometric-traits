//! Fuzz harness for the constrained stress layout.

#![no_main]

use arbitrary::Unstructured;
use geometric_traits::test_utils::{
    check_constrained_stress_invariants, FuzzConstrainedStressCase,
};
use libfuzzer_sys::fuzz_target;

// `arbitrary`, not `arbitrary_take_rest`, so crash files replay in tests
fuzz_target!(|bytes: &[u8]| {
    let Ok(case) = Unstructured::new(bytes).arbitrary::<FuzzConstrainedStressCase>() else {
        return;
    };
    check_constrained_stress_invariants(&case);
});
