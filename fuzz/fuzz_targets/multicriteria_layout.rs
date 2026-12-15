//! Fuzz harness for the multicriteria layout.

#![no_main]

use arbitrary::Unstructured;
use geometric_traits::test_utils::{
    check_multicriteria_layout_invariants, FuzzMulticriteriaCase,
};
use libfuzzer_sys::fuzz_target;

// `arbitrary`, not `arbitrary_take_rest`, so crash files replay in tests
fuzz_target!(|bytes: &[u8]| {
    let Ok(case) = Unstructured::new(bytes).arbitrary::<FuzzMulticriteriaCase>() else {
        return;
    };
    check_multicriteria_layout_invariants(&case);
});
