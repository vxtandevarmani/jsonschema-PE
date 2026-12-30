//! engimura: a JSON Schema validator built three ways.
//!
//! - [`Eval`], the interpreter: reads the schema once into a flat list of
//!   nodes (`schema.rs`), then walks them for each document (`eval.rs`).
//! - [`Fused`], the compiler: one native function per schema node
//!   (Cranelift), validating raw JSON bytes. It parses into a flat tape and
//!   never builds a `serde_json::Value`.
//! - [`FusedLlvm`] (feature `llvm`): the same compiler with LLVM instead of
//!   Cranelift. Slower to compile, faster code.
//!
//! The compiler gives exactly the interpreter's answers: anything it doesn't
//! generate code for runs in the interpreter.
//!
//! Supports JSON Schema draft 2020-12 completely: `$id`/`$anchor`, remote
//! `$ref`s (bundled metaschema plus your own documents, see [`Options`]),
//! `$dynamicRef`, `unevaluatedItems`/`unevaluatedProperties` and
//! `$vocabulary`. `format` is an annotation (not checked), the spec's default.
//! `pattern` uses Rust's `regex` syntax, which matches JavaScript's for
//! common patterns (no lookaround or backreferences).
//!
//! ```
//! let schema = serde_json::json!({"type": "integer", "minimum": 0});
//! let v = engimura::Eval::new(&schema);
//! assert!(v.is_valid(&serde_json::json!(3)));
//! assert!(!v.is_valid(&serde_json::json!(-1)));
//! ```

mod cl;
mod eval;
mod schema;

pub mod fused;
#[cfg(feature = "llvm")]
pub mod fused_llvm;
pub mod tape;

pub use fused::Fused;
#[cfg(feature = "llvm")]
pub use fused_llvm::FusedLlvm;
pub use schema::Options;
pub use tape::{ParseError, Tape};

pub(crate) use eval::json_eq;
pub(crate) use schema::{Id, Schema, Ty};

use serde_json::Value;
use std::collections::HashMap;

/// The interpreter. Build once per schema, then validate many documents.
pub struct Eval {
    pub(crate) nodes: Vec<Schema>,
    pub(crate) root: Id,
    /// per schema resource: its `$dynamicAnchor`s (and `$recursiveAnchor`)
    pub(crate) resources: Vec<HashMap<String, Id>>,
    /// Does any `$dynamicRef`/`$recursiveRef` depend on the path taken to
    /// reach it? Then evaluation tracks the dynamic scope.
    pub(crate) dynamic: bool,
}

impl Eval {
    /// Read the schema once, with default [`Options`].
    pub fn new(schema: &Value) -> Eval {
        Options::new().build(schema)
    }

    /// Does `data` match the schema?
    pub fn is_valid(&self, data: &Value) -> bool {
        self.check(self.root, data)
    }
}
