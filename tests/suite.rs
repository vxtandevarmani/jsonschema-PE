//! Runs the official JSON Schema Test Suite for draft 2020-12, required and
//! optional tests (except optional `format` checks).
//! `cargo test --test suite -- --nocapture` prints any failures and the counts.

use engimura::{Eval, Fused, Options};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

fn suite() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("suite")
}

fn json_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd {
        let p = e.unwrap().path();
        if p.is_dir() {
            json_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "json") {
            out.push(p);
        }
    }
    out.sort();
}

/// The suite's remote documents, served at http://localhost:1234/ in its tests.
fn options() -> Options {
    let mut o = Options::new();
    let remotes = suite().join("remotes");
    let mut files = Vec::new();
    json_files(&remotes, &mut files);
    for f in files {
        let rel = f.strip_prefix(&remotes).unwrap().to_string_lossy().replace('\\', "/");
        let doc: Value = serde_json::from_str(&fs::read_to_string(&f).unwrap()).unwrap();
        o = o.resource(&format!("http://localhost:1234/{rel}"), doc);
    }
    o
}

/// (file, group description, schema, [(test description, data, valid)])
type Group = (String, String, Value, Vec<(String, Value, bool)>);

fn groups(optional: bool) -> Vec<Group> {
    let root = suite().join("tests/draft2020-12");
    let mut files = Vec::new();
    json_files(&root, &mut files);
    let mut out = Vec::new();
    for f in files {
        let rel = f.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
        // `format` checking isn't implemented (it's optional in the spec)
        if rel.starts_with("optional") != optional || rel.starts_with("optional/format") {
            continue;
        }
        let json: Value = serde_json::from_str(&fs::read_to_string(&f).unwrap()).unwrap();
        for g in json.as_array().unwrap() {
            let tests = g["tests"].as_array().unwrap().iter().map(|t| {
                (t["description"].as_str().unwrap().to_string(), t["data"].clone(), t["valid"].as_bool().unwrap())
            });
            out.push((
                rel.clone(),
                g["description"].as_str().unwrap().to_string(),
                g["schema"].clone(),
                tests.collect(),
            ));
        }
    }
    out
}

/// Score `Eval`, printing each failure. Returns (passed, failed).
fn score(optional: bool) -> (usize, usize) {
    let opts = options();
    let (mut pass, mut fail) = (0, 0);
    for (file, group, schema, tests) in groups(optional) {
        let e = opts.build(&schema);
        for (desc, data, valid) in tests {
            if e.is_valid(&data) == valid {
                pass += 1;
            } else {
                fail += 1;
                println!("FAIL {file} / {group} / {desc}");
            }
        }
    }
    (pass, fail)
}

/// Every required test must pass.
#[test]
fn eval_suite() {
    let (pass, fail) = score(false);
    println!("required: {pass} passed, {fail} failed");
    assert_eq!(fail, 0);
}

/// Optional tests (ECMA-262 regex details, bignums, ...): reported, not required.
#[test]
fn eval_suite_optional() {
    let (pass, fail) = score(true);
    println!("optional: {pass} passed, {fail} failed");
}

/// The compiler must give exactly the interpreter's answer on every test.
#[test]
fn fused_matches_eval() {
    let opts = options();
    let mut n = 0;
    for (file, group, schema, tests) in groups(false).into_iter().chain(groups(true)) {
        let e = opts.build(&schema);
        let f = Fused::from_eval(opts.build(&schema));
        #[cfg(feature = "llvm")]
        let l = engimura::FusedLlvm::from_eval(opts.build(&schema));
        for (desc, data, _) in tests {
            let bytes = serde_json::to_vec(&data).unwrap();
            let want = e.is_valid(&data);
            assert_eq!(f.is_valid_bytes(&bytes).unwrap(), want, "{file} / {group} / {desc}");
            #[cfg(feature = "llvm")]
            assert_eq!(l.is_valid_bytes(&bytes).unwrap(), want, "llvm: {file} / {group} / {desc}");
            n += 1;
        }
    }
    println!("Fused (and FusedLlvm with --features llvm) agree with Eval on all {n} tests");
}

#[test]
fn prefix_items_is_2020_12() {
    let e = Eval::new(&serde_json::json!({"prefixItems": [{"type": "integer"}]}));
    assert!(!e.is_valid(&serde_json::json!(["x"])));
}
