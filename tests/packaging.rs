//! The packaged crate must not ship `tests/`; unit-test helpers live in `src/test_support`.

use std::path::Path;

fn assert_no_src_references_tests(dir: &Path) {
    for entry in std::fs::read_dir(dir).expect("read src dir") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            assert_no_src_references_tests(&path);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let content = std::fs::read_to_string(&path).expect("read source file");
            assert!(
                !content.contains("../tests/"),
                "{} must not load files from tests/ (omitted from packaged crate)",
                path.display()
            );
        }
    }
}

#[test]
fn package_ships_no_test_files_and_helpers_live_in_src() {
    let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("read Cargo.toml");
    assert!(
        !manifest.contains("/tests/"),
        "Cargo.toml `include` must not list tests/"
    );
    assert_no_src_references_tests(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src")));
}
