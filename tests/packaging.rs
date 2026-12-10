//! The packaged crate must not ship `tests/`; unit-test helpers live in `src/test_support`.

#[test]
fn package_ships_no_test_files_and_helpers_live_in_src() {
    let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("read Cargo.toml");
    let lib = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"))
        .expect("read src/lib.rs");
    assert!(
        !manifest.contains("/tests/"),
        "Cargo.toml `include` must not list tests/"
    );
    assert!(
        !lib.contains("../tests/"),
        "src/lib.rs must not load files from tests/"
    );
}
