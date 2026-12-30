//! Random differential test: mutate realistic documents thousands of times and
//! check the compiler always agrees with the interpreter (and with jsonschema).

use engimura::{Eval, Fused};
use serde_json::{Value, json};

/// Tiny deterministic random number generator (xorshift).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn random_leaf(r: &mut Rng) -> Value {
    match r.pick(10) {
        0 => Value::Null,
        1 => json!(r.pick(2) == 0),
        2 => json!(r.pick(300) as i64 - 50),
        3 => json!((r.pick(20000) as f64) / 100.0 - 20.0),
        4 => json!(1.0),
        5 => json!(""),
        6 => json!("ana@example.com"),
        7 => json!("😀é漢字x"),
        8 => json!("x".repeat(r.pick(80))),
        _ => json!(["admin", "viewer", "nope"][r.pick(3)]),
    }
}

/// Change one random spot in the document.
fn mutate(v: &mut Value, r: &mut Rng, depth: usize) {
    match v {
        Value::Object(o) if !o.is_empty() && depth < 4 && r.pick(4) != 0 => match r.pick(5) {
            0 => {
                let k = o.keys().nth(r.pick(o.len())).unwrap().clone();
                o.remove(&k);
            }
            1 => {
                o.insert(["extra", "zip", "age", "tags", "x"][r.pick(5)].into(), random_leaf(r));
            }
            _ => {
                let k = o.keys().nth(r.pick(o.len())).unwrap().clone();
                mutate(o.get_mut(&k).unwrap(), r, depth + 1);
            }
        },
        Value::Array(a) if !a.is_empty() && depth < 4 && r.pick(4) != 0 => match r.pick(3) {
            0 => a.push(random_leaf(r)),
            1 => {
                a.pop();
            }
            _ => {
                let i = r.pick(a.len());
                mutate(&mut a[i], r, depth + 1);
            }
        },
        _ => *v = random_leaf(r),
    }
}

fn check(schema: &Value, base: Value, seed: u64) {
    let eval = Eval::new(schema);
    let fused = Fused::compile(schema);
    #[cfg(feature = "llvm")]
    let llvm = engimura::FusedLlvm::compile(schema);
    let js = jsonschema::validator_for(schema).unwrap();
    let mut r = Rng(seed);
    assert!(eval.is_valid(&base), "base document must be valid: {base}");
    let (mut valid, mut invalid) = (0, 0);
    for _ in 0..20_000 {
        let mut doc = base.clone();
        for _ in 0..=r.pick(3) {
            mutate(&mut doc, &mut r, 0);
        }
        let want = eval.is_valid(&doc);
        let bytes = serde_json::to_vec_pretty(&doc).unwrap();
        assert_eq!(fused.is_valid_bytes(&bytes).unwrap(), want, "Fused vs Eval on {doc}");
        #[cfg(feature = "llvm")]
        assert_eq!(llvm.is_valid_bytes(&bytes).unwrap(), want, "FusedLlvm vs Eval on {doc}");
        assert_eq!(js.is_valid(&doc), want, "jsonschema vs Eval on {doc}");
        if want { valid += 1 } else { invalid += 1 }
    }
    println!("{base}: {valid} valid / {invalid} invalid mutations, all three agree");
}

#[test]
fn random_user_documents() {
    let schema = json!({
        "type": "object",
        "required": ["id", "name", "email", "roles", "address"],
        "properties": {
            "id": { "type": "integer", "minimum": 1 },
            "name": { "type": "string", "minLength": 1, "maxLength": 64 },
            "email": { "type": "string", "pattern": "^[^@]+@[^@]+$" },
            "age": { "type": "integer", "minimum": 0, "maximum": 150 },
            "active": { "type": "boolean" },
            "roles": { "type": "array", "items": { "enum": ["admin", "editor", "viewer"] }, "maxItems": 5 },
            "scores": { "type": "array", "items": { "type": "number", "minimum": 0, "maximum": 100 } },
            "address": {
                "type": "object",
                "required": ["city", "country"],
                "properties": {
                    "street": { "type": "string" },
                    "city": { "type": "string", "minLength": 1 },
                    "zip": { "type": "string", "minLength": 5, "maxLength": 10 },
                    "country": { "type": "string", "minLength": 2, "maxLength": 2 }
                },
                "additionalProperties": false
            },
            "tags": { "type": "array", "items": { "type": "string", "maxLength": 32 } }
        },
        "additionalProperties": false
    });
    let doc = json!({
        "id": 42, "name": "Ana Lopez", "email": "ana@example.com", "age": 31, "active": true,
        "roles": ["admin", "viewer"], "scores": [88.5, 92.0, 71.25],
        "address": { "street": "1 Infinite Loop", "city": "Cupertino", "zip": "95014", "country": "US" },
        "tags": ["beta", "paid"]
    });
    check(&schema, doc, 0x9E3779B97F4A7C15);
}

#[test]
fn random_logic_documents() {
    let schema = json!({
        "$defs": { "pos": { "type": "number", "exclusiveMinimum": 0 } },
        "type": ["object", "array"],
        "anyOf": [{ "required": ["a"] }, { "required": ["b"] }, { "type": "array", "minItems": 1 }],
        "oneOf": [{ "type": "object", "properties": { "a": { "$ref": "#/$defs/pos" } } }, { "type": "array" }],
        "not": { "type": "object", "required": ["forbidden"] },
        "if": { "properties": { "a": { "type": "integer" } } },
        "then": { "properties": { "b": { "type": "string", "maxLength": 3 } } },
        "else": { "properties": { "b": { "type": "null" } } },
        "prefixItems": [{ "type": "integer" }, { "type": "string" }],
        "items": { "multipleOf": 0.5 }
    });
    check(&schema, json!({ "a": 3, "b": "xy", "c": [1, 2] }), 12345);
    check(&schema, json!([1, "x", 2.5, 3]), 777);
}
