//! `cargo bench` — engimura vs the jsonschema crate, on three schemas.
//! `cargo bench --features llvm` adds the LLVM backend (needs LLVM 18).
//!
//! Contestants:
//! - `tape crane`  engimura `Fused`: compiled at runtime with Cranelift, validates its tape
//! - `tape llvm`   engimura `FusedLlvm`: the same, compiled with LLVM (-O2)
//! - `runtime`     jsonschema `validator_for(&schema)` (schema known at runtime)
//! - `macro`       jsonschema `#[validator(path = ...)]` (schema fixed at build time)
//!
//! Groups, per schema:
//! - `<schema>/is_valid`  validation only, input already parsed (tape or `Value`)
//! - `<schema>/bytes`     the whole job: JSON bytes in, valid/invalid out
//!                        (`runtime`/`macro` parse with serde_json first)
//! - `<schema>/compile`   building a validator (the macro compiles with your program)
//!
//! Schemas and their sample documents live in `benches/schemas/`. The macro
//! reads the same files, so every contestant checks the exact same schema.
//!
//! Filter examples: `cargo bench -- order`, `cargo bench -- /bytes/`.

use criterion::{Criterion, criterion_group, criterion_main};
use engimura::{Fused, Tape};
use serde_json::Value;
use std::hint::black_box;

#[jsonschema::validator(path = "benches/schemas/user.json")]
struct UserMacro;

#[jsonschema::validator(path = "benches/schemas/order.json")]
struct OrderMacro;

#[jsonschema::validator(path = "benches/schemas/batch.json")]
struct BatchMacro;

fn load(name: &str) -> (Value, Vec<u8>, Value) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/schemas");
    let schema: Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}.json")).unwrap()).unwrap();
    let data: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}.data.json")).unwrap()).unwrap();
    let bytes = serde_json::to_vec(&data).unwrap(); // compact, like a request body
    (schema, bytes, data)
}

fn bench_schema(c: &mut Criterion, name: &str, macro_is_valid: fn(&Value) -> bool) {
    let (schema, bytes, data) = load(name);
    let data = &data;

    let crane = Fused::compile(&schema);
    #[cfg(feature = "llvm")]
    let llvm = engimura::FusedLlvm::compile(&schema);
    let runtime = jsonschema::validator_for(&schema).unwrap();

    // Everyone must agree the sample is valid before anything is timed.
    assert!(crane.is_valid_bytes(&bytes).unwrap(), "{name}: tape crane says invalid");
    #[cfg(feature = "llvm")]
    assert!(llvm.is_valid_bytes(&bytes).unwrap(), "{name}: tape llvm says invalid");
    assert!(runtime.is_valid(data), "{name}: runtime says invalid");
    assert!(macro_is_valid(data), "{name}: macro says invalid");

    // ---- validation only ------------------------------------------------------
    let mut tape = Tape::new();
    tape.parse(&bytes).unwrap();
    let mut g = c.benchmark_group(format!("{name}/is_valid"));
    g.bench_function("tape crane", |b| b.iter(|| crane.is_valid_tape(black_box(&tape))));
    #[cfg(feature = "llvm")]
    g.bench_function("tape llvm", |b| b.iter(|| llvm.is_valid_tape(black_box(&tape))));
    g.bench_function("runtime", |b| b.iter(|| runtime.is_valid(black_box(data))));
    g.bench_function("macro", |b| b.iter(|| macro_is_valid(black_box(data))));
    g.finish();

    // ---- the whole job: bytes in, yes/no out --------------------------------------
    let mut g = c.benchmark_group(format!("{name}/bytes"));
    g.bench_function("tape crane", |b| b.iter(|| crane.is_valid_bytes(black_box(&bytes)).unwrap()));
    #[cfg(feature = "llvm")]
    g.bench_function("tape llvm", |b| b.iter(|| llvm.is_valid_bytes(black_box(&bytes)).unwrap()));
    g.bench_function("runtime", |b| {
        b.iter(|| runtime.is_valid(&serde_json::from_slice::<Value>(black_box(&bytes)).unwrap()))
    });
    g.bench_function("macro", |b| {
        b.iter(|| macro_is_valid(&serde_json::from_slice::<Value>(black_box(&bytes)).unwrap()))
    });
    g.finish();

    // ---- compile ---------------------------------------------------------------------
    let mut g = c.benchmark_group(format!("{name}/compile"));
    g.sample_size(10);
    g.bench_function("tape crane", |b| b.iter(|| Fused::compile(black_box(&schema))));
    #[cfg(feature = "llvm")]
    g.bench_function("tape llvm", |b| b.iter(|| engimura::FusedLlvm::compile(black_box(&schema))));
    g.bench_function("runtime", |b| b.iter(|| jsonschema::validator_for(black_box(&schema)).unwrap()));
    g.finish();
}

fn benches(c: &mut Criterion) {
    bench_schema(c, "user", |v| UserMacro::is_valid(v));
    bench_schema(c, "order", |v| OrderMacro::is_valid(v));
    bench_schema(c, "batch", |v| BatchMacro::is_valid(v));
}

criterion_group!(group, benches);
criterion_main!(group);
