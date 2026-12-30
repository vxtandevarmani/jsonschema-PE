//! Cranelift plumbing for the compiler (`fused.rs`).
//!
//! - `Backend`: the JIT module, one declared function per schema node, a
//!   to-do list of nodes whose body still has to be written.
//! - `Fx`: the function currently being written, with the small building
//!   blocks both compilers use (guards, calls, inline byte comparison).
//!
//! Every compiled node has the signature `(value pointer, eval pointer) -> u8`
//! where the result is 1 for valid, 0 for invalid.

use crate::Id;
use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Block, FuncRef, Function, InstBuilder, MemFlags, Signature, Type, UserFuncName, Value, types,
};
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};
use std::collections::HashMap;
use std::sync::OnceLock;

pub(crate) const I8: Type = types::I8;
pub(crate) const I64: Type = types::I64;
pub(crate) const F64: Type = types::F64;

/// Owns the machine code. Dropping it frees the code.
pub(crate) struct Code {
    module: Option<JITModule>,
}

impl Drop for Code {
    fn drop(&mut self) {
        if let Some(m) = self.module.take() {
            // SAFETY: the only pointers into this code live in the validator
            // that owns this `Code`, which is being dropped.
            unsafe { m.free_memory() };
        }
    }
}

pub(crate) struct Backend {
    pub module: JITModule,
    sig: Signature,
    pub fns: HashMap<Id, FuncId>,
    pub todo: Vec<Id>,
}

impl Backend {
    /// Cranelift always targets the CPU it runs on (it detects its features).
    pub fn new() -> Backend {
        let module = JITModule::new(JITBuilder::with_isa(host_isa(), cranelift_module::default_libcall_names()));
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(I64));
        sig.params.push(AbiParam::new(I64));
        sig.returns.push(AbiParam::new(I8));
        Backend { module, sig, fns: HashMap::new(), todo: Vec::new() }
    }

    /// The function for node `id`, declaring it (and queueing its body) if new.
    pub fn func_for(&mut self, id: Id) -> FuncId {
        if let Some(&f) = self.fns.get(&id) {
            return f;
        }
        let f = self.module.declare_function(&format!("node{id}"), Linkage::Local, &self.sig).unwrap();
        self.fns.insert(id, f);
        self.todo.push(id);
        f
    }

    /// Write every queued node with `compile(fx, id)`, then finish the code.
    /// Returns the machine code and the root function's address. If `ir` is
    /// given, the Cranelift IR of every function is appended to it.
    pub fn build(
        mut self,
        root: Id,
        mut ir: Option<&mut String>,
        mut compile: impl FnMut(&mut Fx, Id),
    ) -> (Code, *const u8) {
        let mut ctx: Context = self.module.make_context();
        let mut fctx = FunctionBuilderContext::new();
        let root_fn = self.func_for(root);
        while let Some(id) = self.todo.pop() {
            let fid = self.fns[&id];
            ctx.func.signature = self.sig.clone();
            ctx.func.name = UserFuncName::user(0, fid.as_u32());
            {
                let mut fx = Fx::new(&mut ctx.func, &mut fctx, &mut self);
                compile(&mut fx, id);
                fx.finish();
            }
            if let Some(out) = ir.as_deref_mut() {
                out.push_str(&format!("; node {id}\n{}\n", ctx.func.display()));
            }
            self.module
                .define_function(fid, &mut ctx)
                .unwrap_or_else(|e| panic!("Cranelift rejected node {id}: {e:?}\n{}", ctx.func.display()));
            self.module.clear_context(&mut ctx);
        }
        self.module.finalize_definitions().unwrap();
        let root = self.module.get_finalized_function(root_fn);
        (Code { module: Some(self.module) }, root)
    }
}

/// The code generator for this CPU (detected once; cloning is cheap).
fn host_isa() -> OwnedTargetIsa {
    static ISA: OnceLock<OwnedTargetIsa> = OnceLock::new();
    ISA.get_or_init(|| {
        let mut flags = settings::builder();
        flags.set("opt_level", "speed").unwrap();
        // the IR checker costs as much as compiling; our IR is checked by the tests
        flags.set("enable_verifier", if cfg!(debug_assertions) { "true" } else { "false" }).unwrap();
        // what `JITBuilder::with_flags` sets for JIT code
        flags.set("use_colocated_libcalls", "false").unwrap();
        flags.set("is_pic", "false").unwrap();
        cranelift_native::builder()
            .expect("this CPU is not supported by Cranelift")
            .finish(settings::Flags::new(flags))
            .unwrap()
    })
    .clone()
}

/// The function being written.
pub(crate) struct Fx<'a> {
    pub b: FunctionBuilder<'a>,
    pub be: &'a mut Backend,
    /// block that returns 0 (invalid)
    pub fail: Block,
    /// the two parameters: the value being checked, and the `Eval`
    pub data: Value,
    pub ev: Value,
    frefs: HashMap<FuncId, FuncRef>,
}

impl<'a> Fx<'a> {
    fn new(func: &'a mut Function, fctx: &'a mut FunctionBuilderContext, be: &'a mut Backend) -> Fx<'a> {
        let mut b = FunctionBuilder::new(func, fctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let fail = b.create_block(); // filled in by `finish`
        b.switch_to_block(entry);
        let (data, ev) = (b.block_params(entry)[0], b.block_params(entry)[1]);
        Fx { b, be, fail, data, ev, frefs: HashMap::new() }
    }

    fn finish(mut self) {
        self.b.switch_to_block(self.fail);
        self.ret_const(0);
        self.b.seal_all_blocks();
        self.b.finalize();
    }

    pub fn int(&mut self, n: u64) -> Value {
        self.b.ins().iconst(I64, n as i64)
    }

    pub fn ret_const(&mut self, v: u8) {
        let c = self.b.ins().iconst(I8, v as i64);
        self.b.ins().return_(&[c]);
    }

    /// `x <cc> constant`, as a 0/1 byte
    pub fn cmp(&mut self, cc: IntCC, x: Value, c: u64) -> Value {
        self.b.ins().icmp_imm(cc, x, c as i64)
    }

    /// If `cond` (0/1) is 0, the node fails. Otherwise continue.
    pub fn guard(&mut self, cond: Value) {
        let ok = self.b.create_block();
        self.b.ins().brif(cond, ok, &[], self.fail, &[]);
        self.b.switch_to_block(ok);
    }

    /// Jump to `target` if `cond`, else continue here.
    pub fn branch_if(&mut self, cond: Value, target: Block) {
        let next = self.b.create_block();
        self.b.ins().brif(cond, target, &[], next, &[]);
        self.b.switch_to_block(next);
    }

    /// Run `body` only when `cond` is 1.
    pub fn when(&mut self, cond: Value, body: impl FnOnce(&mut Self)) {
        let (then, after) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(cond, then, &[], after, &[]);
        self.b.switch_to_block(then);
        body(self);
        self.b.ins().jump(after, &[]);
        self.b.switch_to_block(after);
    }

    /// Call the compiled function of node `id` on `data`. Result: 0/1 byte.
    pub fn call_node(&mut self, id: Id, data: Value) -> Value {
        let fid = self.be.func_for(id);
        let fref = match self.frefs.get(&fid) {
            Some(&f) => f,
            None => {
                let f = self.be.module.declare_func_in_func(fid, self.b.func);
                self.frefs.insert(fid, f);
                f
            }
        };
        let call = self.b.ins().call(fref, &[data, self.ev]);
        let r = self.b.inst_results(call)[0];
        self.b.ins().icmp_imm(IntCC::NotEqual, r, 0)
    }

    /// Call a Rust function at a fixed address.
    pub fn call_addr(&mut self, addr: usize, params: &[Type], ret: Type, args: &[Value]) -> Value {
        let mut sig = self.be.module.make_signature();
        sig.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        sig.returns.push(AbiParam::new(ret));
        let sigref = self.b.import_signature(sig);
        let callee = self.b.ins().iconst(I64, addr as i64);
        let call = self.b.ins().call_indirect(sigref, callee, args);
        self.b.inst_results(call)[0]
    }

    /// Call a helper returning u8; result as 0/1.
    pub fn call_check(&mut self, addr: usize, args: &[Value]) -> Value {
        let params = vec![I64; args.len()];
        let r = self.call_addr(addr, &params, I8, args);
        self.b.ins().icmp_imm(IntCC::NotEqual, r, 0)
    }

    /// Load a `ty` at byte offset `off` from an aligned pointer.
    pub fn load(&mut self, ty: Type, p: Value, off: i32) -> Value {
        self.b.ins().load(ty, MemFlags::trusted(), p, off)
    }

    /// Do the `n` bytes at `p` equal `want`? (`n == want.len()` is already
    /// known.) Compared inline with a few overlapping loads, never reading
    /// outside `p .. p + n`. Result: 0/1 byte.
    pub fn bytes_eq(&mut self, p: Value, want: &[u8]) -> Value {
        let n = want.len();
        if n == 0 {
            return self.b.ins().iconst(I8, 1);
        }
        // chunks (offset, width) covering 0..n
        let mut chunks = Vec::new();
        let w = match n {
            1 => 1,
            2 | 3 => 2,
            4..=7 => 4,
            _ => 8,
        };
        let mut off = 0;
        while off + w < n {
            chunks.push((off, w));
            off += w;
        }
        chunks.push((n - w, w)); // last one may overlap the previous
        let mut flags = MemFlags::new();
        flags.set_notrap();
        let mut diff = None;
        for (off, w) in chunks {
            let ty = match w {
                1 => types::I8,
                2 => types::I16,
                4 => types::I32,
                _ => types::I64,
            };
            // the constant as the load will see it (native byte order)
            let c = &want[off..off + w];
            let expect = match w {
                1 => c[0] as u64,
                2 => u16::from_ne_bytes([c[0], c[1]]) as u64,
                4 => u32::from_ne_bytes([c[0], c[1], c[2], c[3]]) as u64,
                _ => u64::from_ne_bytes(c.try_into().unwrap()),
            };
            let got = self.b.ins().load(ty, flags, p, off as i32);
            let x = self.b.ins().bxor_imm(got, expect as i64);
            let x = if ty == I64 { x } else { self.b.ins().uextend(I64, x) };
            diff = Some(match diff {
                None => x,
                Some(d) => self.b.ins().bor(d, x),
            });
        }
        self.b.ins().icmp_imm(IntCC::Equal, diff.unwrap(), 0)
    }
}
