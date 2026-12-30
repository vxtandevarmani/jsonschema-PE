//! The same bytes compiler as `fused.rs`, but generating code with LLVM
//! instead of Cranelift. Optional: build with `--features llvm` (needs LLVM 18).
//!
//! LLVM compiles 10-30x slower than Cranelift but optimizes much harder:
//! at `-O2` it inlines the small per-node functions by itself (so there is
//! no hand-written inliner here) and targets this exact CPU.
//!
//! The generated code does exactly what `fused.rs` generates; read that file
//! first. Rare keywords fall back to the interpreter the same way.

use crate::fused::{TAPE, h_enum, h_fallback, h_pattern, needs_fallback, string_options};
use crate::tape::{self, ParseError, Tape};
use crate::{Eval, Id, Schema, Ty};
use inkwell::attributes::AttributeLoc;
use inkwell::basic_block::BasicBlock;
use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::execution_engine::ExecutionEngine;
use inkwell::intrinsics::Intrinsic;
use inkwell::module::{Linkage, Module};
use inkwell::passes::PassBuilderOptions;
use inkwell::targets::{CodeModel, InitializationConfig, RelocMode, Target, TargetMachine};
use inkwell::types::{BasicTypeEnum, FunctionType};
use inkwell::values::{BasicMetadataValueEnum, BasicValueEnum, FloatValue, FunctionValue, IntValue, PointerValue};
use inkwell::{AddressSpace, FloatPredicate, IntPredicate, OptimizationLevel};
use std::collections::{BTreeMap, HashMap};
use std::sync::Once;

/// Every compiled node: (tape value pointer, eval) -> 0 or 1.
type NodeFn = unsafe extern "C" fn(*const u64, *const Eval) -> u8;

pub struct FusedLlvm {
    root: NodeFn,
    // drop order: machine code before the LLVM context
    _engine: ExecutionEngine<'static>,
    _context: Box<Context>,
    eval: Box<Eval>,
}

impl FusedLlvm {
    pub fn compile(schema: &serde_json::Value) -> FusedLlvm {
        Self::from_eval(Eval::new(schema))
    }

    /// Compile an interpreter built with custom `Options`.
    pub fn from_eval(eval: Eval) -> FusedLlvm {
        static INIT: Once = Once::new();
        INIT.call_once(|| Target::initialize_native(&InitializationConfig::default()).unwrap());

        let eval = Box::new(eval);
        let context = Box::new(Context::create());
        // SAFETY: boxed (stable address), dropped after `_engine` (field order).
        let ctx: &'static Context = unsafe { &*(context.as_ref() as *const Context) };
        let module = ctx.create_module("schema");
        build(ctx, &module, &eval);
        optimize(ctx, &module);
        let engine = module.create_jit_execution_engine(OptimizationLevel::Default).unwrap();
        let root = unsafe { engine.get_function::<NodeFn>("root").unwrap().into_raw() };
        FusedLlvm { root, _engine: engine, _context: context, eval }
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
}

fn build<'ctx>(ctx: &'ctx Context, module: &Module<'ctx>, eval: &Eval) {
    let mut cg = Codegen::new(ctx, module, &eval.nodes, eval.dynamic);
    cg.function_for(eval.root);
    while let Some(id) = cg.todo.pop() {
        cg.compile_node(id);
    }
    let root = cg.fns[&eval.root];
    root.set_linkage(Linkage::External);
    root.as_global_value().set_name("root");
    module.verify().unwrap_or_else(|e| panic!("bad IR: {e}\n{}", module.print_to_string()));
}

/// Optimize for THIS machine: target this exact CPU and run LLVM's `-O2`
/// pipeline (`OptimizationLevel::Default` is -O2 for code generation too).
fn optimize<'ctx>(ctx: &'ctx Context, module: &Module<'ctx>) {
    let triple = TargetMachine::get_default_triple();
    let cpu = TargetMachine::get_host_cpu_name().to_string();
    let features = TargetMachine::get_host_cpu_features().to_string();
    let tm = Target::from_triple(&triple)
        .unwrap()
        .create_target_machine(
            &triple,
            &cpu,
            &features,
            OptimizationLevel::Default,
            RelocMode::Default,
            CodeModel::JITDefault,
        )
        .unwrap();
    module.set_triple(&tm.get_triple());
    module.set_data_layout(&tm.get_target_data().get_data_layout());
    for f in module.get_functions().filter(|f| f.count_basic_blocks() > 0) {
        f.add_attribute(AttributeLoc::Function, ctx.create_string_attribute("target-cpu", &cpu));
        f.add_attribute(AttributeLoc::Function, ctx.create_string_attribute("target-features", &features));
    }
    module.run_passes("default<O2>", &tm, PassBuilderOptions::create()).expect("LLVM optimization failed");
}

// ===========================================================================
// Codegen
// ===========================================================================

#[derive(Clone, Copy)]
struct Helper<'ctx> {
    ty: FunctionType<'ctx>,
    addr: usize,
}

struct Codegen<'a, 'ctx> {
    ctx: &'ctx Context,
    module: &'a Module<'ctx>,
    b: Builder<'ctx>,
    nodes: &'a [Schema],
    dynamic: bool,
    /// all helpers have the signature (eval, node id, tape pointer) -> u8
    helper_ty: FunctionType<'ctx>,
    fns: HashMap<Id, FunctionValue<'ctx>>,
    todo: Vec<Id>,
    // the function being written
    func: Option<FunctionValue<'ctx>>,
    p: Option<PointerValue<'ctx>>,
    ev: Option<PointerValue<'ctx>>,
    fail: Option<BasicBlock<'ctx>>,
}

impl<'a, 'ctx> Codegen<'a, 'ctx> {
    fn new(ctx: &'ctx Context, module: &'a Module<'ctx>, nodes: &'a [Schema], dynamic: bool) -> Self {
        let p = ctx.ptr_type(AddressSpace::default());
        let helper_ty = ctx.i8_type().fn_type(&[p.into(), ctx.i64_type().into(), p.into()], false);
        Codegen {
            ctx,
            module,
            b: ctx.create_builder(),
            nodes,
            dynamic,
            helper_ty,
            fns: HashMap::new(),
            todo: Vec::new(),
            func: None,
            p: None,
            ev: None,
            fail: None,
        }
    }

    fn function_for(&mut self, id: Id) -> FunctionValue<'ctx> {
        if let Some(&f) = self.fns.get(&id) {
            return f;
        }
        let ptr = self.ptr_ty();
        let ty = self.ctx.i8_type().fn_type(&[ptr.into(), ptr.into()], false);
        let f = self.module.add_function(&format!("node{id}"), ty, Some(Linkage::Internal));
        self.fns.insert(id, f);
        self.todo.push(id);
        f
    }

    // ---- basic IR pieces ---------------------------------------------------------

    fn i64c(&self, n: u64) -> IntValue<'ctx> {
        self.ctx.i64_type().const_int(n, false)
    }

    fn ptr_ty(&self) -> inkwell::types::PointerType<'ctx> {
        self.ctx.ptr_type(AddressSpace::default())
    }

    fn cmp(&self, pred: IntPredicate, a: IntValue<'ctx>, b: u64) -> IntValue<'ctx> {
        self.b.build_int_compare(pred, a, self.i64c(b), "").unwrap()
    }

    fn or(&self, a: IntValue<'ctx>, b: IntValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_or(a, b, "").unwrap()
    }

    fn guard(&self, cond: IntValue<'ctx>) {
        let ok = self.ctx.append_basic_block(self.func.unwrap(), "ok");
        self.b.build_conditional_branch(cond, ok, self.fail.unwrap()).unwrap();
        self.b.position_at_end(ok);
    }

    fn when(&mut self, cond: IntValue<'ctx>, body: impl FnOnce(&mut Self)) {
        let f = self.func.unwrap();
        let (then, after) = (self.ctx.append_basic_block(f, "then"), self.ctx.append_basic_block(f, "after"));
        self.b.build_conditional_branch(cond, then, after).unwrap();
        self.b.position_at_end(then);
        body(self);
        self.b.build_unconditional_branch(after).unwrap();
        self.b.position_at_end(after);
    }

    fn ret(&self, v: u64) {
        self.b.build_return(Some(&self.ctx.i8_type().const_int(v, false))).unwrap();
    }

    fn call_node(&mut self, id: Id, at: PointerValue<'ctx>) -> IntValue<'ctx> {
        let f = self.function_for(id);
        let r = self.b.build_call(f, &[at.into(), self.ev.unwrap().into()], "").unwrap();
        let r = r.try_as_basic_value().basic().unwrap().into_int_value();
        self.b.build_int_compare(IntPredicate::NE, r, self.ctx.i8_type().const_zero(), "").unwrap()
    }

    /// Call a Rust helper through its address, baked in as a constant.
    fn call_helper(&self, f: *const (), id: Id) -> IntValue<'ctx> {
        let h = Helper { ty: self.helper_ty, addr: f as usize };
        let addr = self.i64c(h.addr as u64).const_to_pointer(self.ptr_ty());
        let args: [BasicMetadataValueEnum; 3] =
            [self.ev.unwrap().into(), self.i64c(id as u64).into(), self.p.unwrap().into()];
        let r = self.b.build_indirect_call(h.ty, addr, &args, "").unwrap();
        let r = r.try_as_basic_value().basic().unwrap().into_int_value();
        self.b.build_int_compare(IntPredicate::NE, r, self.ctx.i8_type().const_zero(), "").unwrap()
    }

    fn intrinsic(&self, name: &str) -> FunctionValue<'ctx> {
        Intrinsic::find(name).unwrap().get_declaration(self.module, &[self.ctx.f64_type().into()]).unwrap()
    }

    fn call_f(&self, f: FunctionValue<'ctx>, x: FloatValue<'ctx>) -> FloatValue<'ctx> {
        let r = self.b.build_call(f, &[x.into()], "").unwrap();
        r.try_as_basic_value().basic().unwrap().into_float_value()
    }

    // ---- reading the tape --------------------------------------------------------

    /// Word `k` of the value at `p`.
    fn word(&self, p: PointerValue<'ctx>, k: u64) -> IntValue<'ctx> {
        let at = unsafe { self.b.build_gep(self.ctx.i64_type(), p, &[self.i64c(k)], "").unwrap() };
        self.b.build_load(self.ctx.i64_type(), at, "").unwrap().into_int_value()
    }

    fn ptr_word(&self, p: PointerValue<'ctx>, k: u64) -> PointerValue<'ctx> {
        let at = unsafe { self.b.build_gep(self.ctx.i64_type(), p, &[self.i64c(k)], "").unwrap() };
        self.b.build_load(self.ptr_ty(), at, "").unwrap().into_pointer_value()
    }

    /// `p` plus `n` words.
    fn skip(&self, p: PointerValue<'ctx>, n: IntValue<'ctx>) -> PointerValue<'ctx> {
        unsafe { self.b.build_gep(self.ctx.i64_type(), p, &[n], "").unwrap() }
    }

    fn tag(&self, p: PointerValue<'ctx>) -> IntValue<'ctx> {
        let hdr = self.word(p, 0);
        self.b.build_and(hdr, self.i64c(0xff), "tag").unwrap()
    }

    /// The count/length stored above the tag.
    fn count(&self, p: PointerValue<'ctx>) -> IntValue<'ctx> {
        let hdr = self.word(p, 0);
        self.b.build_right_shift(hdr, self.i64c(8), false, "n").unwrap()
    }

    /// Number of words the value at `p` takes.
    fn size(&self, p: PointerValue<'ctx>) -> IntValue<'ctx> {
        let tag = self.tag(p);
        let small =
            self.b.build_select(self.cmp(IntPredicate::ULE, tag, tape::FLOAT), self.i64c(2), self.i64c(3), "").unwrap();
        let small =
            self.b.build_select(self.cmp(IntPredicate::ULE, tag, tape::FALSE), self.i64c(1).into(), small, "").unwrap();
        let big = self.word(p, 1); // safe: the tape is padded at the end
        self.b
            .build_select(self.cmp(IntPredicate::UGE, tag, tape::ARR), big.into(), small, "")
            .unwrap()
            .into_int_value()
    }

    fn is_number(&self, tag: IntValue<'ctx>) -> IntValue<'ctx> {
        self.cmp(IntPredicate::ULT, self.b.build_int_sub(tag, self.i64c(tape::INT), "").unwrap(), 3)
    }

    /// The number at `p` as f64.
    fn number(&self, tag: IntValue<'ctx>) -> FloatValue<'ctx> {
        let f64t = self.ctx.f64_type();
        let bits = self.word(self.p.unwrap(), 1);
        let as_i = self.b.build_signed_int_to_float(bits, f64t, "").unwrap();
        let as_u = self.b.build_unsigned_int_to_float(bits, f64t, "").unwrap();
        let as_f = self.b.build_bit_cast(bits, f64t, "").unwrap();
        let x = self.b.build_select(self.cmp(IntPredicate::EQ, tag, tape::UINT), as_u.into(), as_f, "").unwrap();
        self.b.build_select(self.cmp(IntPredicate::EQ, tag, tape::INT), as_i.into(), x, "").unwrap().into_float_value()
    }

    /// Is the value an integer? (INT, UINT, or a FLOAT with no fraction)
    fn is_integer(&self, tag: IntValue<'ctx>) -> IntValue<'ctx> {
        let f =
            self.b.build_bit_cast(self.word(self.p.unwrap(), 1), self.ctx.f64_type(), "").unwrap().into_float_value();
        let whole = self
            .b
            .build_float_compare(FloatPredicate::OEQ, f, self.call_f(self.intrinsic("llvm.floor"), f), "")
            .unwrap();
        let inf = self.ctx.f64_type().const_float(f64::INFINITY);
        let finite = self
            .b
            .build_float_compare(FloatPredicate::OLT, self.call_f(self.intrinsic("llvm.fabs"), f), inf, "")
            .unwrap();
        let float_int = self.b.build_and(whole, finite, "").unwrap();
        let float_case = self.b.build_and(self.cmp(IntPredicate::EQ, tag, tape::FLOAT), float_int, "").unwrap();
        let int_case = self.or(self.cmp(IntPredicate::EQ, tag, tape::INT), self.cmp(IntPredicate::EQ, tag, tape::UINT));
        self.or(int_case, float_case)
    }

    /// A constant holding `bytes` (raw, may contain NUL).
    fn bytes_const(&self, bytes: &[u8]) -> PointerValue<'ctx> {
        let c = self.ctx.const_string(bytes, false);
        let g = self.module.add_global(c.get_type(), None, "str");
        g.set_initializer(&c);
        g.set_constant(true);
        g.set_linkage(Linkage::Private);
        g.as_pointer_value()
    }

    /// `memcmp(a, b, n) == 0`; LLVM turns this into a few loads for short constants.
    fn memcmp_eq(&self, a: PointerValue<'ctx>, b: PointerValue<'ctx>, n: usize) -> IntValue<'ctx> {
        let memcmp = self.module.get_function("memcmp").unwrap_or_else(|| {
            let p = self.ptr_ty();
            let ty = self.ctx.i32_type().fn_type(&[p.into(), p.into(), self.ctx.i64_type().into()], false);
            self.module.add_function("memcmp", ty, Some(Linkage::External))
        });
        let r = self.b.build_call(memcmp, &[a.into(), b.into(), self.i64c(n as u64).into()], "").unwrap();
        let r = r.try_as_basic_value().basic().unwrap().into_int_value();
        self.b.build_int_compare(IntPredicate::EQ, r, r.get_type().const_zero(), "").unwrap()
    }

    /// Branch on which of `keys` the string at `s` equals: jumps to
    /// `targets[i]` for key i, or to `none`. Switches on length first.
    fn match_string(
        &mut self,
        s: PointerValue<'ctx>,
        keys: &[&str],
        targets: &[BasicBlock<'ctx>],
        none: BasicBlock<'ctx>,
    ) {
        let f = self.func.unwrap();
        let len = self.count(s);
        let bytes = self.ptr_word(s, 1);
        let mut by_len: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, k) in keys.iter().enumerate() {
            by_len.entry(k.len()).or_default().push(i);
        }
        let mut cases = Vec::new();
        let mut groups = Vec::new();
        for (l, idxs) in by_len {
            let bb = self.ctx.append_basic_block(f, "len");
            cases.push((self.i64c(l as u64), bb));
            groups.push((bb, idxs));
        }
        self.b.build_switch(len, none, &cases).unwrap();
        for (bb, idxs) in groups {
            self.b.position_at_end(bb);
            for i in idxs {
                if keys[i].is_empty() {
                    self.b.build_unconditional_branch(targets[i]).unwrap();
                    break;
                }
                let next = self.ctx.append_basic_block(f, "next_key");
                let eq = self.memcmp_eq(bytes, self.bytes_const(keys[i].as_bytes()), keys[i].len());
                self.b.build_conditional_branch(eq, targets[i], next).unwrap();
                self.b.position_at_end(next);
            }
            if self.b.get_insert_block().unwrap().get_terminator().is_none() {
                self.b.build_unconditional_branch(none).unwrap();
            }
        }
    }

    // ---- one schema node ---------------------------------------------------------

    fn compile_node(&mut self, id: Id) {
        let f = self.fns[&id];
        let nodes = self.nodes;
        let s = &nodes[id];
        self.func = Some(f);
        self.p = Some(f.get_nth_param(0).unwrap().into_pointer_value());
        self.ev = Some(f.get_nth_param(1).unwrap().into_pointer_value());
        let entry = self.ctx.append_basic_block(f, "entry");
        let fail = self.ctx.append_basic_block(f, "fail");
        self.fail = Some(fail);
        self.b.position_at_end(fail);
        self.ret(0);
        self.b.position_at_end(entry);

        if let Some(b) = s.always {
            self.ret(b as u64);
            return;
        }
        if self.dynamic || needs_fallback(s) {
            let r = self.call_helper(h_fallback as *const (), id);
            let r = self.b.build_int_z_extend(r, self.ctx.i8_type(), "").unwrap();
            self.b.build_return(Some(&r)).unwrap();
            return;
        }
        let p = self.p.unwrap();
        for &r in &s.refs {
            let ok = self.call_node(r, p);
            self.guard(ok);
        }
        let tag = self.tag(p);
        let is = |cg: &Self, t: u64| cg.cmp(IntPredicate::EQ, tag, t);

        if let Some(types) = &s.types {
            let mut any = self.ctx.bool_type().const_zero();
            for t in types {
                let c = match t {
                    Ty::Null => is(self, tape::NULL),
                    Ty::Boolean => self.or(is(self, tape::TRUE), is(self, tape::FALSE)),
                    Ty::Integer => self.is_integer(tag),
                    Ty::Number => self.is_number(tag),
                    Ty::String => is(self, tape::STR),
                    Ty::Array => is(self, tape::ARR),
                    Ty::Object => is(self, tape::OBJ),
                };
                any = self.or(any, c);
            }
            self.guard(any);
        }

        if s.enum_.is_some() || s.const_.is_some() {
            match string_options(s) {
                Some(opts) => {
                    self.guard(is(self, tape::STR));
                    let pass = self.ctx.append_basic_block(f, "in_enum");
                    let targets = vec![pass; opts.len()];
                    self.match_string(p, &opts, &targets, fail);
                    self.b.position_at_end(pass);
                }
                None => {
                    let ok = self.call_helper(h_enum as *const (), id);
                    self.guard(ok);
                }
            }
        }

        self.compile_logic(s);

        let has_num = s.minimum.is_some()
            || s.maximum.is_some()
            || s.exclusive_minimum.is_some()
            || s.exclusive_maximum.is_some()
            || s.multiple_of.is_some();
        if has_num {
            let is_num = self.is_number(tag);
            self.when(is_num, |cg| cg.compile_number(s, tag));
        }
        if s.min_length.is_some() || s.max_length.is_some() || s.pattern.is_some() {
            let is_str = is(self, tape::STR);
            self.when(is_str, |cg| {
                let chars = cg.word(p, 2); // counted by the parser
                if let Some(m) = s.min_length {
                    cg.guard(cg.cmp(IntPredicate::UGE, chars, m as u64));
                }
                if let Some(m) = s.max_length {
                    cg.guard(cg.cmp(IntPredicate::ULE, chars, m as u64));
                }
                if s.pattern.is_some() {
                    let ok = cg.call_helper(h_pattern as *const (), id);
                    cg.guard(ok);
                }
            });
        }
        if s.min_items.is_some() || s.max_items.is_some() || !s.prefix_items.is_empty() || s.items.is_some() {
            let is_arr = is(self, tape::ARR);
            self.when(is_arr, |cg| cg.compile_array(s));
        }
        if s.min_properties.is_some()
            || s.max_properties.is_some()
            || !s.required.is_empty()
            || !s.properties.is_empty()
            || s.additional_properties.is_some()
        {
            let is_obj = is(self, tape::OBJ);
            self.when(is_obj, |cg| cg.compile_object(s));
        }
        self.ret(1);
    }

    fn compile_number(&mut self, s: &Schema, tag: IntValue<'ctx>) {
        let x = self.number(tag);
        let fc =
            |cg: &Self, pred, c: f64| cg.b.build_float_compare(pred, x, cg.ctx.f64_type().const_float(c), "").unwrap();
        for (pred, m) in [
            (FloatPredicate::OGE, s.minimum),
            (FloatPredicate::OLE, s.maximum),
            (FloatPredicate::OGT, s.exclusive_minimum),
            (FloatPredicate::OLT, s.exclusive_maximum),
        ] {
            if let Some(m) = m {
                self.guard(fc(self, pred, m));
            }
        }
        if let Some(m) = s.multiple_of {
            // q = x / m must be (within 1e-9) a whole number; an infinite q
            // gives NaN here, which fails the comparison
            let f64t = self.ctx.f64_type();
            let q = self.b.build_float_div(x, f64t.const_float(m), "").unwrap();
            let r = self.call_f(self.intrinsic("llvm.round"), q);
            let diff = self.call_f(self.intrinsic("llvm.fabs"), self.b.build_float_sub(q, r, "").unwrap());
            self.guard(self.b.build_float_compare(FloatPredicate::OLE, diff, f64t.const_float(1e-9), "").unwrap());
        }
    }

    fn compile_logic(&mut self, s: &Schema) {
        let p = self.p.unwrap();
        let f = self.func.unwrap();
        for &sub in &s.all_of {
            let ok = self.call_node(sub, p);
            self.guard(ok);
        }
        if let Some(list) = &s.any_of {
            let pass = self.ctx.append_basic_block(f, "any_pass");
            for &sub in list {
                let ok = self.call_node(sub, p);
                let next = self.ctx.append_basic_block(f, "any_next");
                self.b.build_conditional_branch(ok, pass, next).unwrap();
                self.b.position_at_end(next);
            }
            self.b.build_unconditional_branch(self.fail.unwrap()).unwrap();
            self.b.position_at_end(pass);
        }
        if let Some(list) = &s.one_of {
            let mut n = self.i64c(0);
            for &sub in list {
                let ok = self.call_node(sub, p);
                let one = self.b.build_int_z_extend(ok, self.ctx.i64_type(), "").unwrap();
                n = self.b.build_int_add(n, one, "").unwrap();
            }
            self.guard(self.cmp(IntPredicate::EQ, n, 1));
        }
        if let Some(n) = s.not {
            let r = self.call_node(n, p);
            self.guard(self.b.build_not(r, "").unwrap());
        }
        if let Some(cond) = s.if_ {
            let c = self.call_node(cond, p);
            let (t, e, done) = (
                self.ctx.append_basic_block(f, "then"),
                self.ctx.append_basic_block(f, "else"),
                self.ctx.append_basic_block(f, "endif"),
            );
            self.b.build_conditional_branch(c, t, e).unwrap();
            for (bb, branch) in [(t, s.then_), (e, s.else_)] {
                self.b.position_at_end(bb);
                if let Some(b) = branch {
                    let ok = self.call_node(b, p);
                    self.guard(ok);
                }
                self.b.build_unconditional_branch(done).unwrap();
            }
            self.b.position_at_end(done);
        }
    }

    /// Local variables live in stack slots; LLVM's optimizer turns them into
    /// registers. Slots go in the entry block so they're allocated once.
    fn slot(&self, ty: BasicTypeEnum<'ctx>, init: BasicValueEnum<'ctx>) -> PointerValue<'ctx> {
        let entry = self.func.unwrap().get_first_basic_block().unwrap();
        let here = self.b.get_insert_block().unwrap();
        match entry.get_first_instruction() {
            Some(i) => self.b.position_before(&i),
            None => self.b.position_at_end(entry),
        }
        let slot = self.b.build_alloca(ty, "").unwrap();
        self.b.position_at_end(here);
        self.b.build_store(slot, init).unwrap();
        slot
    }

    /// Loop over `count` items starting at `first`, calling `body(i, item)`.
    /// For objects (`pairs`), `item` points at the key and the value follows
    /// it 3 words later. The loop steps over each item by its size.
    fn for_each(
        &mut self,
        first: PointerValue<'ctx>,
        count: IntValue<'ctx>,
        pairs: bool,
        mut body: impl FnMut(&mut Self, IntValue<'ctx>, PointerValue<'ctx>),
    ) {
        let f = self.func.unwrap();
        let (i64t, ptr) = (self.ctx.i64_type(), self.ptr_ty());
        let i_slot = self.slot(i64t.into(), self.i64c(0).into());
        let cur_slot = self.slot(ptr.into(), first.into());
        let (head, item, done) = (
            self.ctx.append_basic_block(f, "loop"),
            self.ctx.append_basic_block(f, "item"),
            self.ctx.append_basic_block(f, "loop_end"),
        );
        self.b.build_unconditional_branch(head).unwrap();

        self.b.position_at_end(head);
        let i = self.b.build_load(i64t, i_slot, "i").unwrap().into_int_value();
        let more = self.b.build_int_compare(IntPredicate::ULT, i, count, "").unwrap();
        self.b.build_conditional_branch(more, item, done).unwrap();

        self.b.position_at_end(item);
        let cur = self.b.build_load(ptr, cur_slot, "cur").unwrap().into_pointer_value();
        body(self, i, cur);
        let value = if pairs { self.skip(cur, self.i64c(3)) } else { cur };
        let next = self.skip(value, self.size(value));
        self.b.build_store(cur_slot, next).unwrap();
        let i_next = self.b.build_int_add(i, self.i64c(1), "").unwrap();
        self.b.build_store(i_slot, i_next).unwrap();
        self.b.build_unconditional_branch(head).unwrap();

        self.b.position_at_end(done);
    }

    fn compile_array(&mut self, s: &Schema) {
        let p = self.p.unwrap();
        let count = self.count(p);
        if let Some(m) = s.min_items {
            self.guard(self.cmp(IntPredicate::UGE, count, m as u64));
        }
        if let Some(m) = s.max_items {
            self.guard(self.cmp(IntPredicate::ULE, count, m as u64));
        }
        if s.prefix_items.is_empty() && s.items.is_none() {
            return;
        }
        let first = self.skip(p, self.i64c(2));
        self.for_each(first, count, false, |cg, i, item| {
            // prefixItems[i] for the first positions, `items` for the rest
            let f = cg.func.unwrap();
            let after = cg.ctx.append_basic_block(f, "checked");
            let rest = cg.ctx.append_basic_block(f, "rest");
            let mut cases = Vec::new();
            for (k, &sub) in s.prefix_items.iter().enumerate() {
                let bb = cg.ctx.append_basic_block(f, "prefix");
                cases.push((cg.i64c(k as u64), bb, sub));
            }
            let switch_cases: Vec<_> = cases.iter().map(|(v, bb, _)| (*v, *bb)).collect();
            cg.b.build_switch(i, rest, &switch_cases).unwrap();
            for (_, bb, sub) in cases {
                cg.b.position_at_end(bb);
                let ok = cg.call_node(sub, item);
                cg.guard(ok);
                cg.b.build_unconditional_branch(after).unwrap();
            }
            cg.b.position_at_end(rest);
            if let Some(sub) = s.items {
                let ok = cg.call_node(sub, item);
                cg.guard(ok);
            }
            cg.b.build_unconditional_branch(after).unwrap();
            cg.b.position_at_end(after);
        });
    }

    fn compile_object(&mut self, s: &Schema) {
        let p = self.p.unwrap();
        let count = self.count(p);
        if let Some(m) = s.min_properties {
            self.guard(self.cmp(IntPredicate::UGE, count, m as u64));
        }
        if let Some(m) = s.max_properties {
            self.guard(self.cmp(IntPredicate::ULE, count, m as u64));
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

        let seen = self.slot(self.ctx.i64_type().into(), self.i64c(0).into());
        let first = self.skip(p, self.i64c(2));
        self.for_each(first, count, true, |cg, _i, key| {
            let f = cg.func.unwrap();
            let value = cg.skip(key, cg.i64c(3));
            let next = cg.ctx.append_basic_block(f, "next_pair");
            let unclaimed = cg.ctx.append_basic_block(f, "unclaimed");
            let targets: Vec<BasicBlock> = keys.iter().map(|_| cg.ctx.append_basic_block(f, "key")).collect();
            let names: Vec<&str> = keys.iter().map(|(k, _, _)| *k).collect();
            cg.match_string(key, &names, &targets, unclaimed);

            for (bb, (_, prop, bit)) in targets.iter().zip(&keys) {
                cg.b.position_at_end(*bb);
                if let Some(bit) = bit {
                    let old = cg.b.build_load(cg.ctx.i64_type(), seen, "").unwrap().into_int_value();
                    let new = cg.b.build_or(old, cg.i64c(1 << bit), "").unwrap();
                    cg.b.build_store(seen, new).unwrap();
                }
                match prop {
                    Some(sub) => {
                        let ok = cg.call_node(*sub, value);
                        cg.guard(ok);
                        cg.b.build_unconditional_branch(next).unwrap();
                    }
                    // a required key that isn't in `properties` is still "additional"
                    None => {
                        cg.b.build_unconditional_branch(unclaimed).unwrap();
                    }
                }
            }
            cg.b.position_at_end(unclaimed);
            if let Some(extra) = s.additional_properties {
                let ok = cg.call_node(extra, value);
                cg.guard(ok);
            }
            cg.b.build_unconditional_branch(next).unwrap();
            cg.b.position_at_end(next);
        });
        if need != 0 {
            let got = self.b.build_load(self.ctx.i64_type(), seen, "").unwrap().into_int_value();
            let both = self.b.build_and(got, self.i64c(need), "").unwrap();
            self.guard(self.cmp(IntPredicate::EQ, both, need));
        }
    }
}
