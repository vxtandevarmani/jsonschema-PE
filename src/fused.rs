//! The bytes compiler: validate JSON bytes without building `serde_json::Value`.
//!
//! `Fused::compile(&schema)` generates one native function per schema node,
//! but the functions read a `Tape` (see `tape.rs`): JSON parsed
//! into flat 64-bit words with no allocation per value.
//!
//! Because the tape layout is ours, the generated code needs no helpers on
//! the hot path:
//! - types, numbers, string lengths and array/object sizes are plain loads;
//! - object keys are matched inline: switch on the key's length, then compare
//!   its bytes with the schema's property names (constants in the code);
//! - `required` is a bit mask filled while walking the object once.
//!
//! Small child schemas are inlined: their checks are written straight into
//! the parent's code instead of being a call (`require` / `test`). Cranelift
//! doesn't inline functions itself, so this is where most of the speed is.
//!
//! Rare keywords make a node fall back to the interpreter (the tape value is
//! converted to a `serde_json::Value` first), so answers always match `Eval`.

use crate::cl::{Backend, Code, F64, Fx, I8, I64};
use crate::tape::{self, ParseError, Tape};
use crate::{Eval, Id, Schema, Ty};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{Block, BlockArg, InstBuilder, MemFlags, Value};
use cranelift_frontend::Switch;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

/// Every compiled node: (tape value pointer, eval) -> 0 or 1.
type NodeFn = unsafe extern "C" fn(*const u64, *const Eval) -> u8;

// ===========================================================================
// Public API
// ===========================================================================

pub struct Fused {
    root: NodeFn,
    eval: Box<Eval>,
    _code: Code,
}

thread_local! {
    /// one reusable tape per thread, so validating allocates nothing
    pub(crate) static TAPE: RefCell<Tape> = RefCell::new(Tape::new());
}

impl Fused {
    pub fn compile(schema: &serde_json::Value) -> Fused {
        Self::from_eval(Eval::new(schema))
    }

    /// Compile an interpreter built with custom `Options`.
    pub fn from_eval(eval: Eval) -> Fused {
        let eval = Box::new(eval);
        let (code, root) = build(&eval, None);
        // SAFETY: `root` has the NodeFn signature (see `cl::Backend`).
        let root = unsafe { std::mem::transmute::<*const u8, NodeFn>(root) };
        Fused { root, eval, _code: code }
    }

    /// Parse and validate JSON bytes. `Err` if the bytes are not valid JSON.
    pub fn is_valid_bytes(&self, json: &[u8]) -> Result<bool, ParseError> {
        TAPE.with(|t| {
            let mut t = t.borrow_mut();
            t.parse(json)?;
            Ok(self.is_valid_tape(&t))
        })
    }

    /// Validate an already-parsed tape.
    pub fn is_valid_tape(&self, t: &Tape) -> bool {
        unsafe { (self.root)(t.root(), &*self.eval) != 0 }
    }

    /// The generated Cranelift IR, for reading.
    pub fn ir(schema: &serde_json::Value) -> String {
        let eval = Eval::new(schema);
        let mut out = String::new();
        build(&eval, Some(&mut out));
        out
    }
}

fn build(eval: &Eval, ir: Option<&mut String>) -> (Code, *const u8) {
    let g = Gen { nodes: &eval.nodes, dynamic: eval.dynamic, inlining: RefCell::default(), costs: RefCell::default() };
    Backend::new().build(eval.root, ir, |fx, id| g.compile_node(fx, id))
}

// ===========================================================================
// Helpers (cold path only)
// ===========================================================================

/// Run the whole node in the interpreter.
pub(crate) extern "C" fn h_fallback(ev: *const Eval, id: u64, p: *const u64) -> u8 {
    let (ev, v) = unsafe { (&*ev, tape::value_at(p)) };
    ev.check(id as usize, &v) as u8
}

/// `enum` / `const` with non-string values.
pub(crate) extern "C" fn h_enum(ev: *const Eval, id: u64, p: *const u64) -> u8 {
    let (ev, v) = unsafe { (&*ev, tape::value_at(p)) };
    let s = &ev.nodes[id as usize];
    (s.enum_.as_ref().is_none_or(|o| o.iter().any(|x| crate::json_eq(x, &v)))
        && s.const_.as_ref().is_none_or(|c| crate::json_eq(c, &v))) as u8
}

/// `pattern` (regex) on a string.
pub(crate) extern "C" fn h_pattern(ev: *const Eval, id: u64, p: *const u64) -> u8 {
    let (ev, text) = unsafe { (&*ev, tape::str_at(p)) };
    ev.nodes[id as usize].pattern.as_ref().is_none_or(|re| re.is_match(text)) as u8
}

/// If the node's `enum` (or `const`) allows only strings, those strings.
pub(crate) fn string_options(s: &Schema) -> Option<Vec<&str>> {
    match (&s.enum_, &s.const_) {
        (Some(opts), None) => opts.iter().map(serde_json::Value::as_str).collect(),
        (None, Some(c)) => c.as_str().map(|c| vec![c]),
        _ => None,
    }
}

/// Keywords this backend leaves to the interpreter.
pub(crate) fn needs_fallback(s: &Schema) -> bool {
    s.unique_items
        || s.contains.is_some()
        || !s.pattern_properties.is_empty()
        || s.property_names.is_some()
        || !s.dependent_schemas.is_empty()
        || !s.dependent_required.is_empty()
        || s.dyn_ref.is_some()
        || s.unevaluated_items.is_some()
        || s.unevaluated_properties.is_some()
        || s.required.iter().collect::<std::collections::HashSet<_>>().len() > 64 // bit mask size
}

// ===========================================================================
// Codegen
// ===========================================================================

struct Gen<'n> {
    nodes: &'n [Schema],
    /// `$dynamicRef`s need the dynamic scope: the interpreter does everything
    dynamic: bool,
    /// nodes being inlined right now (to stop at recursion)
    inlining: RefCell<Vec<Id>>,
    /// memo for `cost`
    costs: RefCell<HashMap<Id, usize>>,
}

/// Inline a child node whose whole subtree costs at most this many keywords.
const INLINE_BUDGET: usize = 40;
/// ... and never nest inlined nodes deeper than this.
const INLINE_DEPTH: usize = 8;

/// Word `k` of the tape value at `p`.
fn word(fx: &mut Fx, p: Value, k: i32) -> Value {
    fx.load(I64, p, 8 * k)
}

fn tag(fx: &mut Fx, p: Value) -> Value {
    let hdr = word(fx, p, 0);
    fx.b.ins().band_imm(hdr, 0xff)
}

/// The count/length stored above the tag.
fn count(fx: &mut Fx, p: Value) -> Value {
    let hdr = word(fx, p, 0);
    fx.b.ins().ushr_imm(hdr, 8)
}

/// `p` plus `n` words.
fn skip(fx: &mut Fx, p: Value, n: Value) -> Value {
    let bytes = fx.b.ins().ishl_imm(n, 3);
    fx.b.ins().iadd(p, bytes)
}

fn skip_const(fx: &mut Fx, p: Value, n: i64) -> Value {
    fx.b.ins().iadd_imm(p, 8 * n)
}

/// Number of words the value at `p` takes.
fn size(fx: &mut Fx, p: Value) -> Value {
    let t = tag(fx, p);
    let (one, two, three) = (fx.int(1), fx.int(2), fx.int(3));
    let le_float = fx.cmp(IntCC::UnsignedLessThanOrEqual, t, tape::FLOAT);
    let small = fx.b.ins().select(le_float, two, three);
    let le_false = fx.cmp(IntCC::UnsignedLessThanOrEqual, t, tape::FALSE);
    let small = fx.b.ins().select(le_false, one, small);
    let big = word(fx, p, 1); // safe: the tape is padded at the end
    let is_big = fx.cmp(IntCC::UnsignedGreaterThanOrEqual, t, tape::ARR);
    fx.b.ins().select(is_big, big, small)
}

/// 0/1: is `t` one of the three number tags?
fn is_number(fx: &mut Fx, t: Value) -> Value {
    let rel = fx.b.ins().iadd_imm(t, -(tape::INT as i64));
    fx.cmp(IntCC::UnsignedLessThan, rel, 3)
}

/// The number at `p` as f64.
fn number(fx: &mut Fx, p: Value, t: Value) -> Value {
    let bits = word(fx, p, 1);
    let as_i = fx.b.ins().fcvt_from_sint(F64, bits);
    let as_u = fx.b.ins().fcvt_from_uint(F64, bits);
    let as_f = fx.b.ins().bitcast(F64, MemFlags::new(), bits);
    let is_u = fx.cmp(IntCC::Equal, t, tape::UINT);
    let x = fx.b.ins().select(is_u, as_u, as_f);
    let is_i = fx.cmp(IntCC::Equal, t, tape::INT);
    fx.b.ins().select(is_i, as_i, x)
}

/// Is the value an integer? (INT, UINT, or a FLOAT with no fraction)
fn is_integer(fx: &mut Fx, p: Value, t: Value) -> Value {
    let bits = word(fx, p, 1);
    let f = fx.b.ins().bitcast(F64, MemFlags::new(), bits);
    let floor = fx.b.ins().floor(f);
    let whole = fx.b.ins().fcmp(FloatCC::Equal, f, floor);
    let fabs = fx.b.ins().fabs(f);
    let inf = fx.b.ins().f64const(f64::INFINITY);
    let finite = fx.b.ins().fcmp(FloatCC::LessThan, fabs, inf);
    let float_int = fx.b.ins().band(whole, finite);
    let is_float = fx.cmp(IntCC::Equal, t, tape::FLOAT);
    let float_case = fx.b.ins().band(is_float, float_int);
    let (a, b) = (fx.cmp(IntCC::Equal, t, tape::INT), fx.cmp(IntCC::Equal, t, tape::UINT));
    let int_case = fx.b.ins().bor(a, b);
    fx.b.ins().bor(int_case, float_case)
}

/// Branch on which of `keys` the string at `s` equals: jumps to
/// `targets[i]` for key i, or to `none`. Switches on length first.
fn match_string(fx: &mut Fx, s: Value, keys: &[&str], targets: &[Block], none: Block) {
    let len = count(fx, s);
    let bytes = word(fx, s, 1);
    let mut by_len: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, k) in keys.iter().enumerate() {
        by_len.entry(k.len()).or_default().push(i);
    }
    let mut sw = Switch::new();
    let mut groups = Vec::new();
    for (l, idxs) in by_len {
        let bb = fx.b.create_block();
        sw.set_entry(l as u128, bb);
        groups.push((bb, idxs));
    }
    sw.emit(&mut fx.b, len, none);
    for (bb, idxs) in groups {
        fx.b.switch_to_block(bb);
        let mut done = false;
        for i in idxs {
            if keys[i].is_empty() {
                fx.b.ins().jump(targets[i], &[]);
                done = true;
                break;
            }
            let eq = fx.bytes_eq(bytes, keys[i].as_bytes());
            fx.branch_if(eq, targets[i]);
        }
        if !done {
            fx.b.ins().jump(none, &[]);
        }
    }
}

/// Loop over `n` items starting at `first`, calling `body(fx, i, item)`.
/// For objects (`pairs`), `item` points at the key and the value follows
/// it 3 words later. The loop steps over each item by its size.
fn for_each(fx: &mut Fx, first: Value, n: Value, pairs: bool, body: impl FnOnce(&mut Fx, Value, Value)) {
    let i_var = fx.b.declare_var(I64);
    let cur_var = fx.b.declare_var(I64);
    let zero = fx.int(0);
    fx.b.def_var(i_var, zero);
    fx.b.def_var(cur_var, first);
    let (head, item, done) = (fx.b.create_block(), fx.b.create_block(), fx.b.create_block());
    fx.b.ins().jump(head, &[]);

    fx.b.switch_to_block(head);
    let i = fx.b.use_var(i_var);
    let more = fx.b.ins().icmp(IntCC::UnsignedLessThan, i, n);
    fx.b.ins().brif(more, item, &[], done, &[]);

    fx.b.switch_to_block(item);
    let cur = fx.b.use_var(cur_var);
    body(fx, i, cur);
    let value = if pairs { skip_const(fx, cur, 3) } else { cur };
    let sz = size(fx, value);
    let next = skip(fx, value, sz);
    fx.b.def_var(cur_var, next);
    let i_next = fx.b.ins().iadd_imm(i, 1);
    fx.b.def_var(i_var, i_next);
    fx.b.ins().jump(head, &[]);

    fx.b.switch_to_block(done);
}

impl Gen<'_> {
    // ---- inlining ---------------------------------------------------------------

    /// Roughly how much code node `id` and everything under it produces
    /// (one per keyword). Recursive schemas cost "infinity".
    fn cost(&self, id: Id) -> usize {
        if let Some(&c) = self.costs.borrow().get(&id) {
            return c;
        }
        self.costs.borrow_mut().insert(id, usize::MAX); // in progress: a cycle
        let s = &self.nodes[id];
        let c = if s.always.is_some() || self.dynamic || needs_fallback(s) {
            1
        } else {
            let mut children: Vec<Id> = s.refs.clone();
            children.extend(&s.all_of);
            children.extend(s.any_of.iter().flatten());
            children.extend(s.one_of.iter().flatten());
            children.extend(s.not.iter().chain(&s.if_).chain(&s.then_).chain(&s.else_));
            children.extend(&s.prefix_items);
            children.extend(s.items.iter().chain(&s.additional_properties));
            children.extend(s.properties.iter().map(|(_, c)| *c));
            let own = [s.types.is_some(), s.enum_.is_some() || s.const_.is_some(), s.minimum.is_some()]
                .iter()
                .filter(|&&b| b)
                .count()
                + [s.maximum, s.exclusive_minimum, s.exclusive_maximum, s.multiple_of].iter().flatten().count()
                + [s.min_length, s.max_length, s.min_items, s.max_items, s.min_properties, s.max_properties]
                    .iter()
                    .flatten()
                    .count()
                + s.pattern.is_some() as usize
                + s.required.len();
            children.iter().fold(own + 1, |acc, &c| acc.saturating_add(self.cost(c)))
        };
        self.costs.borrow_mut().insert(id, c);
        c
    }

    fn should_inline(&self, id: Id) -> bool {
        let stack = self.inlining.borrow();
        stack.len() < INLINE_DEPTH && !stack.contains(&id) && self.cost(id) <= INLINE_BUDGET
    }

    /// Node `id` must hold for the value at `p`, or the current node fails.
    fn require(&self, fx: &mut Fx, id: Id, p: Value) {
        if self.should_inline(id) {
            self.inlining.borrow_mut().push(id);
            self.emit(fx, id, p);
            self.inlining.borrow_mut().pop();
        } else {
            let ok = fx.call_node(id, p);
            fx.guard(ok);
        }
    }

    /// Does node `id` hold for the value at `p`? 0/1, without failing.
    fn test(&self, fx: &mut Fx, id: Id, p: Value) -> Value {
        if !self.should_inline(id) {
            return fx.call_node(id, p);
        }
        // inline it with its own fail block; both ends meet at `done`
        let (no, done) = (fx.b.create_block(), fx.b.create_block());
        let result = fx.b.append_block_param(done, I8);
        let outer_fail = std::mem::replace(&mut fx.fail, no);
        self.require(fx, id, p);
        let yes = fx.b.ins().iconst(I8, 1);
        fx.b.ins().jump(done, &[BlockArg::Value(yes)]);
        fx.b.switch_to_block(no);
        let zero = fx.b.ins().iconst(I8, 0);
        fx.b.ins().jump(done, &[BlockArg::Value(zero)]);
        fx.fail = outer_fail;
        fx.b.switch_to_block(done);
        result
    }

    fn helper(&self, fx: &mut Fx, f: *const (), id: Id, p: Value) -> Value {
        let (ev, idv) = (fx.ev, fx.int(id as u64));
        fx.call_check(f as usize, &[ev, idv, p])
    }

    // ---- one schema node ----------------------------------------------------------

    /// The function for node `id`.
    fn compile_node(&self, fx: &mut Fx, id: Id) {
        let p = fx.data;
        self.emit(fx, id, p);
        fx.ret_const(1);
    }

    /// Write the checks of node `id` on the value at `p`: jump to `fx.fail`
    /// if one fails, otherwise carry on in the current block.
    fn emit(&self, fx: &mut Fx, id: Id, p: Value) {
        let s = &self.nodes[id];
        if let Some(b) = s.always {
            if !b {
                fx.b.ins().jump(fx.fail, &[]);
                let dead = fx.b.create_block(); // nothing reaches the code after this
                fx.b.switch_to_block(dead);
            }
            return;
        }
        if self.dynamic || needs_fallback(s) {
            let ok = self.helper(fx, h_fallback as *const (), id, p);
            fx.guard(ok);
            return;
        }
        for &r in &s.refs {
            self.require(fx, r, p);
        }
        let t = tag(fx, p);
        let is = |fx: &mut Fx, k: u64| fx.cmp(IntCC::Equal, t, k);

        if let Some(types) = &s.types {
            let mut any = fx.b.ins().iconst(I8, 0);
            for ty in types {
                let c = match ty {
                    Ty::Null => is(fx, tape::NULL),
                    Ty::Boolean => {
                        let (a, b) = (is(fx, tape::TRUE), is(fx, tape::FALSE));
                        fx.b.ins().bor(a, b)
                    }
                    Ty::Integer => is_integer(fx, p, t),
                    Ty::Number => is_number(fx, t),
                    Ty::String => is(fx, tape::STR),
                    Ty::Array => is(fx, tape::ARR),
                    Ty::Object => is(fx, tape::OBJ),
                };
                any = fx.b.ins().bor(any, c);
            }
            fx.guard(any);
        }

        if s.enum_.is_some() || s.const_.is_some() {
            match string_options(s) {
                Some(opts) => {
                    let is_str = is(fx, tape::STR);
                    fx.guard(is_str);
                    let pass = fx.b.create_block();
                    let targets = vec![pass; opts.len()];
                    let fail = fx.fail;
                    match_string(fx, p, &opts, &targets, fail);
                    fx.b.switch_to_block(pass);
                }
                None => {
                    let ok = self.helper(fx, h_enum as *const (), id, p);
                    fx.guard(ok);
                }
            }
        }

        self.compile_logic(fx, s, p);

        let has_num = s.minimum.is_some()
            || s.maximum.is_some()
            || s.exclusive_minimum.is_some()
            || s.exclusive_maximum.is_some()
            || s.multiple_of.is_some();
        if has_num {
            let is_num = is_number(fx, t);
            fx.when(is_num, |fx| self.compile_number(fx, s, p, t));
        }
        if s.min_length.is_some() || s.max_length.is_some() || s.pattern.is_some() {
            let is_str = is(fx, tape::STR);
            fx.when(is_str, |fx| {
                let chars = word(fx, p, 2); // counted by the parser
                if let Some(m) = s.min_length {
                    let ok = fx.cmp(IntCC::UnsignedGreaterThanOrEqual, chars, m as u64);
                    fx.guard(ok);
                }
                if let Some(m) = s.max_length {
                    let ok = fx.cmp(IntCC::UnsignedLessThanOrEqual, chars, m as u64);
                    fx.guard(ok);
                }
                if s.pattern.is_some() {
                    let ok = self.helper(fx, h_pattern as *const (), id, p);
                    fx.guard(ok);
                }
            });
        }
        if s.min_items.is_some() || s.max_items.is_some() || !s.prefix_items.is_empty() || s.items.is_some() {
            let is_arr = is(fx, tape::ARR);
            fx.when(is_arr, |fx| self.compile_array(fx, s, p));
        }
        if s.min_properties.is_some()
            || s.max_properties.is_some()
            || !s.required.is_empty()
            || !s.properties.is_empty()
            || s.additional_properties.is_some()
        {
            let is_obj = is(fx, tape::OBJ);
            fx.when(is_obj, |fx| self.compile_object(fx, s, p));
        }
    }

    fn compile_number(&self, fx: &mut Fx, s: &Schema, p: Value, t: Value) {
        let x = number(fx, p, t);
        for (cc, m) in [
            (FloatCC::GreaterThanOrEqual, s.minimum),
            (FloatCC::LessThanOrEqual, s.maximum),
            (FloatCC::GreaterThan, s.exclusive_minimum),
            (FloatCC::LessThan, s.exclusive_maximum),
        ] {
            if let Some(m) = m {
                let c = fx.b.ins().f64const(m);
                let ok = fx.b.ins().fcmp(cc, x, c);
                fx.guard(ok);
            }
        }
        if let Some(m) = s.multiple_of {
            // q = x / m must be (within 1e-9) a whole number; an infinite q
            // gives NaN here, which fails the comparison
            let mc = fx.b.ins().f64const(m);
            let q = fx.b.ins().fdiv(x, mc);
            let r = fx.b.ins().nearest(q);
            let d = fx.b.ins().fsub(q, r);
            let diff = fx.b.ins().fabs(d);
            let eps = fx.b.ins().f64const(1e-9);
            let close = fx.b.ins().fcmp(FloatCC::LessThanOrEqual, diff, eps);
            fx.guard(close);
        }
    }

    fn compile_logic(&self, fx: &mut Fx, s: &Schema, p: Value) {
        for &sub in &s.all_of {
            self.require(fx, sub, p);
        }
        if let Some(list) = &s.any_of {
            let pass = fx.b.create_block();
            for &sub in list {
                let ok = self.test(fx, sub, p);
                fx.branch_if(ok, pass);
            }
            fx.b.ins().jump(fx.fail, &[]);
            fx.b.switch_to_block(pass);
        }
        if let Some(list) = &s.one_of {
            let mut n = fx.int(0);
            for &sub in list {
                let ok = self.test(fx, sub, p);
                let one = fx.b.ins().uextend(I64, ok);
                n = fx.b.ins().iadd(n, one);
            }
            let ok = fx.cmp(IntCC::Equal, n, 1);
            fx.guard(ok);
        }
        if let Some(n) = s.not {
            let r = self.test(fx, n, p);
            let ok = fx.b.ins().bxor_imm(r, 1);
            fx.guard(ok);
        }
        if let Some(cond) = s.if_ {
            let c = self.test(fx, cond, p);
            let (then_bb, else_bb, done) = (fx.b.create_block(), fx.b.create_block(), fx.b.create_block());
            fx.b.ins().brif(c, then_bb, &[], else_bb, &[]);
            for (bb, branch) in [(then_bb, s.then_), (else_bb, s.else_)] {
                fx.b.switch_to_block(bb);
                if let Some(b) = branch {
                    self.require(fx, b, p);
                }
                fx.b.ins().jump(done, &[]);
            }
            fx.b.switch_to_block(done);
        }
    }

    fn compile_array(&self, fx: &mut Fx, s: &Schema, p: Value) {
        let n = count(fx, p);
        if let Some(m) = s.min_items {
            let ok = fx.cmp(IntCC::UnsignedGreaterThanOrEqual, n, m as u64);
            fx.guard(ok);
        }
        if let Some(m) = s.max_items {
            let ok = fx.cmp(IntCC::UnsignedLessThanOrEqual, n, m as u64);
            fx.guard(ok);
        }
        if s.prefix_items.is_empty() && s.items.is_none() {
            return;
        }
        let first = skip_const(fx, p, 2);
        for_each(fx, first, n, false, |fx, i, item| {
            // prefixItems[i] for the first positions, `items` for the rest
            let (after, rest) = (fx.b.create_block(), fx.b.create_block());
            let mut sw = Switch::new();
            let mut cases = Vec::new();
            for (k, &sub) in s.prefix_items.iter().enumerate() {
                let bb = fx.b.create_block();
                sw.set_entry(k as u128, bb);
                cases.push((bb, sub));
            }
            sw.emit(&mut fx.b, i, rest);
            for (bb, sub) in cases {
                fx.b.switch_to_block(bb);
                self.require(fx, sub, item);
                fx.b.ins().jump(after, &[]);
            }
            fx.b.switch_to_block(rest);
            if let Some(sub) = s.items {
                self.require(fx, sub, item);
            }
            fx.b.ins().jump(after, &[]);
            fx.b.switch_to_block(after);
        });
    }

    fn compile_object(&self, fx: &mut Fx, s: &Schema, p: Value) {
        let n = count(fx, p);
        if let Some(m) = s.min_properties {
            let ok = fx.cmp(IntCC::UnsignedGreaterThanOrEqual, n, m as u64);
            fx.guard(ok);
        }
        if let Some(m) = s.max_properties {
            let ok = fx.cmp(IntCC::UnsignedLessThanOrEqual, n, m as u64);
            fx.guard(ok);
        }
        if s.required.is_empty() && s.properties.is_empty() && s.additional_properties.is_none() {
            return;
        }

        // Every key the schema names: (key, its property schema, its required bit)
        let mut required: Vec<&str> = Vec::new();
        for r in &s.required {
            if !required.contains(&r.as_str()) {
                required.push(r);
            }
        }
        let mut keys: Vec<(&str, Option<Id>, Option<u64>)> = Vec::new();
        for (k, sub) in &s.properties {
            if !keys.iter().any(|(x, _, _)| x == k) {
                keys.push((k, Some(*sub), None));
            }
        }
        for (bit, r) in required.iter().enumerate() {
            match keys.iter_mut().find(|(x, _, _)| x == r) {
                Some(entry) => entry.2 = Some(bit as u64),
                None => keys.push((r, None, Some(bit as u64))),
            }
        }
        let need: u64 = if required.is_empty() { 0 } else { u64::MAX >> (64 - required.len()) };

        // `seen`: bit i set once required key i has been seen
        let seen = fx.b.declare_var(I64);
        let zero = fx.int(0);
        fx.b.def_var(seen, zero);
        let first = skip_const(fx, p, 2);
        for_each(fx, first, n, true, |fx, _i, key| {
            let value = skip_const(fx, key, 3);
            let (next, unclaimed) = (fx.b.create_block(), fx.b.create_block());
            let targets: Vec<Block> = keys.iter().map(|_| fx.b.create_block()).collect();
            let names: Vec<&str> = keys.iter().map(|(k, _, _)| *k).collect();
            match_string(fx, key, &names, &targets, unclaimed);

            for (bb, (_, prop, bit)) in targets.iter().zip(&keys) {
                fx.b.switch_to_block(*bb);
                if let Some(bit) = bit {
                    let old = fx.b.use_var(seen);
                    let new = fx.b.ins().bor_imm(old, (1u64 << bit) as i64);
                    fx.b.def_var(seen, new);
                }
                match prop {
                    Some(sub) => {
                        self.require(fx, *sub, value);
                        fx.b.ins().jump(next, &[]);
                    }
                    // a required key that isn't in `properties` is still "additional"
                    None => {
                        fx.b.ins().jump(unclaimed, &[]);
                    }
                }
            }
            fx.b.switch_to_block(unclaimed);
            if let Some(extra) = s.additional_properties {
                self.require(fx, extra, value);
            }
            fx.b.ins().jump(next, &[]);
            fx.b.switch_to_block(next);
        });
        if need != 0 {
            let got = fx.b.use_var(seen);
            let both = fx.b.ins().band_imm(got, need as i64);
            let ok = fx.cmp(IntCC::Equal, both, need);
            fx.guard(ok);
        }
    }
}
