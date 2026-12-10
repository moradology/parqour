//! The packaged crate must contain every file `src/lib.rs` loads by path under `cfg(test)`.

#[test]
fn package_includes_shared_test_helpers() {
    let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("read Cargo.toml");
    let lib = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"))
        .expect("read src/lib.rs");
    assert!(lib.contains("../tests/common/mod.rs"));
    assert!(
        manifest.contains("\"/tests/common/**/*.rs\""),
        "Cargo.toml `include` must ship tests/common for `cargo test --lib` from the package"
    );
}
