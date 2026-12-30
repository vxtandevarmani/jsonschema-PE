//! Validation: walking the schema nodes over a document.
//!
//! Two things make this more than "check each keyword":
//!
//! - **Dynamic scope.** `$dynamicRef` picks their target by
//!   looking at which schema resources were entered on the way here
//!   (outermost first). Only tracked when the schema has such a ref
//!   (`Eval::dynamic`).
//! - **Annotations.** `unevaluatedItems`/`unevaluatedProperties` apply to the
//!   items/properties no other keyword "evaluated", including keywords in
//!   `allOf`, `$ref`, the passing branches of `anyOf`, and so on. When a node
//!   needs that, it passes a `Marks` (one flag per item or property) down to
//!   the subschemas that apply to the same value; they set the flags for what
//!   they evaluated. Results from failed subschemas are thrown away.

use crate::schema::{Schema, Ty};
use crate::{Eval, Id};
use serde_json::{Map, Value};

/// "Was item i / property i evaluated?" for one array or object
/// (properties are numbered in the object's iteration order).
type Marks = Vec<bool>;

fn marks_for(data: &Value) -> Marks {
    match data {
        Value::Array(a) => vec![false; a.len()],
        Value::Object(o) => vec![false; o.len()],
        _ => Vec::new(),
    }
}

fn merge(into: &mut Marks, from: &Marks) {
    for (a, b) in into.iter_mut().zip(from) {
        *a |= *b;
    }
}

fn mark(m: &mut Option<&mut Marks>, i: usize) {
    if let Some(m) = m {
        m[i] = true;
    }
}

impl Eval {
    /// Check `data` against node `id` (also used by the compilers' fallbacks).
    pub(crate) fn check(&self, id: Id, data: &Value) -> bool {
        let mut scope = Vec::new();
        self.node(id, data, &mut scope, None)
    }

    /// `scope`: the schema resources entered so far (only when `self.dynamic`).
    /// `marks`: if given, record which items/properties this node evaluated.
    fn node(&self, id: Id, data: &Value, scope: &mut Vec<u32>, marks: Option<&mut Marks>) -> bool {
        let s = &self.nodes[id];
        if let Some(b) = s.always {
            return b;
        }
        let entered = self.dynamic && scope.last() != Some(&s.resource);
        if entered {
            scope.push(s.resource);
        }
        let ok = if s.unevaluated_items.is_some() || s.unevaluated_properties.is_some() {
            // this node needs its own marks; afterwards everything is evaluated
            let mut own = marks_for(data);
            let ok = self.keywords(s, data, scope, Some(&mut own)) && self.unevaluated(s, data, scope, &mut own);
            if let (true, Some(m)) = (ok, marks) {
                merge(m, &own);
            }
            ok
        } else {
            self.keywords(s, data, scope, marks)
        };
        if entered {
            scope.pop();
        }
        ok
    }

    /// The target of a `$dynamicRef`: the outermost resource in scope that
    /// declares the anchor, else the static target.
    fn dynamic_target(&self, s: &Schema, scope: &[u32]) -> Option<Id> {
        let dr = s.dyn_ref.as_ref()?;
        for &r in scope {
            if let Some(&id) = self.resources[r as usize].get(&dr.anchor) {
                return Some(id);
            }
        }
        Some(dr.target)
    }

    fn keywords(&self, s: &Schema, data: &Value, scope: &mut Vec<u32>, mut marks: Option<&mut Marks>) -> bool {
        for &r in &s.refs {
            if !self.node(r, data, scope, marks.as_deref_mut()) {
                return false;
            }
        }
        if let Some(t) = self.dynamic_target(s, scope) {
            if !self.node(t, data, scope, marks.as_deref_mut()) {
                return false;
            }
        }
        self.check_any(s, data)
            && self.check_logic(s, data, scope, marks.as_deref_mut())
            && match data {
                Value::Number(_) => check_number(s, data),
                Value::String(text) => check_string(s, text),
                Value::Array(items) => self.check_array(s, items, scope, marks),
                Value::Object(obj) => self.check_object(s, data, obj, scope, marks),
                _ => true,
            }
    }

    /// type, enum, const
    fn check_any(&self, s: &Schema, data: &Value) -> bool {
        if let Some(types) = &s.types {
            if !types.iter().any(|t| matches_type(*t, data)) {
                return false;
            }
        }
        if let Some(options) = &s.enum_ {
            if !options.iter().any(|o| json_eq(o, data)) {
                return false;
            }
        }
        if let Some(c) = &s.const_ {
            if !json_eq(c, data) {
                return false;
            }
        }
        true
    }

    /// allOf, anyOf, oneOf, not, if/then/else, all on the same value.
    /// With `marks`, branches that can fail without failing this node get
    /// their own marks, kept only if the branch passed.
    fn check_logic(&self, s: &Schema, data: &Value, scope: &mut Vec<u32>, mut marks: Option<&mut Marks>) -> bool {
        for &sub in &s.all_of {
            if !self.node(sub, data, scope, marks.as_deref_mut()) {
                return false;
            }
        }
        if let Some(list) = &s.any_of {
            let mut any = false;
            for &sub in list {
                any |= self.branch(sub, data, scope, &mut marks);
                if any && marks.is_none() {
                    break; // nothing more to learn
                }
            }
            if !any {
                return false;
            }
        }
        if let Some(list) = &s.one_of {
            let mut passed = 0;
            for &sub in list {
                passed += self.branch(sub, data, scope, &mut marks) as usize;
                if passed > 1 {
                    return false;
                }
            }
            if passed != 1 {
                return false;
            }
        }
        if let Some(cond) = s.if_ {
            let next = if self.branch(cond, data, scope, &mut marks) { s.then_ } else { s.else_ };
            if let Some(b) = next {
                if !self.node(b, data, scope, marks.as_deref_mut()) {
                    return false;
                }
            }
        }
        if let Some(n) = s.not {
            if self.node(n, data, scope, None) {
                return false;
            }
        }
        true
    }

    /// Try one branch (of anyOf, oneOf, if). With marks, keep its marks only
    /// if it passed.
    fn branch(&self, sub: Id, data: &Value, scope: &mut Vec<u32>, marks: &mut Option<&mut Marks>) -> bool {
        match marks {
            None => self.node(sub, data, scope, None),
            Some(m) => {
                let mut tmp = marks_for(data);
                let ok = self.node(sub, data, scope, Some(&mut tmp));
                if ok {
                    merge(m, &tmp);
                }
                ok
            }
        }
    }

    fn check_array(&self, s: &Schema, items: &[Value], scope: &mut Vec<u32>, mut marks: Option<&mut Marks>) -> bool {
        let n = items.len();
        if s.min_items.is_some_and(|m| n < m) || s.max_items.is_some_and(|m| n > m) {
            return false;
        }
        if s.unique_items {
            for i in 0..n {
                for j in i + 1..n {
                    if json_eq(&items[i], &items[j]) {
                        return false;
                    }
                }
            }
        }
        // prefixItems checks positions 0,1,2...; items checks everything after
        for (i, item) in items.iter().enumerate() {
            let sub = match s.prefix_items.get(i) {
                Some(&sub) => sub,
                None => match s.items {
                    Some(sub) => sub,
                    None => break,
                },
            };
            if !self.node(sub, item, scope, None) {
                return false;
            }
            mark(&mut marks, i);
        }
        if let Some(c) = s.contains {
            let mut hits = 0;
            for (i, item) in items.iter().enumerate() {
                if self.node(c, item, scope, None) {
                    hits += 1;
                    mark(&mut marks, i);
                }
            }
            if hits < s.min_contains.unwrap_or(1) || s.max_contains.is_some_and(|m| hits > m) {
                return false;
            }
        }
        true
    }

    fn check_object(
        &self,
        s: &Schema,
        data: &Value,
        obj: &Map<String, Value>,
        scope: &mut Vec<u32>,
        mut marks: Option<&mut Marks>,
    ) -> bool {
        let n = obj.len();
        if s.min_properties.is_some_and(|m| n < m) || s.max_properties.is_some_and(|m| n > m) {
            return false;
        }
        if !s.required.iter().all(|k| obj.contains_key(k)) {
            return false;
        }
        for (key, deps) in &s.dependent_required {
            if obj.contains_key(key) && !deps.iter().all(|d| obj.contains_key(d)) {
                return false;
            }
        }
        for (key, sub) in &s.dependent_schemas {
            if obj.contains_key(key) && !self.node(*sub, data, scope, marks.as_deref_mut()) {
                return false;
            }
        }
        for (i, (key, value)) in obj.iter().enumerate() {
            if let Some(names) = s.property_names {
                if !self.node(names, &Value::String(key.clone()), scope, None) {
                    return false;
                }
            }
            // properties / patternProperties claim a key; additionalProperties gets the rest
            let mut claimed = false;
            if let Some((_, sub)) = s.properties.iter().find(|(k, _)| k == key) {
                claimed = true;
                if !self.node(*sub, value, scope, None) {
                    return false;
                }
            }
            for (re, sub) in &s.pattern_properties {
                if re.is_match(key) {
                    claimed = true;
                    if !self.node(*sub, value, scope, None) {
                        return false;
                    }
                }
            }
            if !claimed {
                if let Some(extra) = s.additional_properties {
                    if !self.node(extra, value, scope, None) {
                        return false;
                    }
                    claimed = true;
                }
            }
            if claimed {
                mark(&mut marks, i);
            }
        }
        true
    }

    /// unevaluatedItems / unevaluatedProperties: everything not yet marked.
    fn unevaluated(&self, s: &Schema, data: &Value, scope: &mut Vec<u32>, marks: &mut Marks) -> bool {
        let rest: Box<dyn Iterator<Item = (usize, &Value)>> =
            match (data, s.unevaluated_items, s.unevaluated_properties) {
                (Value::Array(a), Some(_), _) => Box::new(a.iter().enumerate()),
                (Value::Object(o), _, Some(_)) => Box::new(o.values().enumerate()),
                _ => return true,
            };
        let sub = if data.is_array() { s.unevaluated_items } else { s.unevaluated_properties }.unwrap();
        for (i, v) in rest {
            if !marks[i] {
                if !self.node(sub, v, scope, None) {
                    return false;
                }
                marks[i] = true;
            }
        }
        true
    }
}

fn check_number(s: &Schema, data: &Value) -> bool {
    let x = data.as_f64().unwrap_or(0.0);
    if s.minimum.is_some_and(|m| x < m)
        || s.maximum.is_some_and(|m| x > m)
        || s.exclusive_minimum.is_some_and(|m| x <= m)
        || s.exclusive_maximum.is_some_and(|m| x >= m)
    {
        return false;
    }
    // 0.0075 / 0.0001 = 74.99999999999999 in floats, so allow a tiny error.
    // (If x / m overflows to infinity, the difference is NaN: not a multiple.)
    s.multiple_of.is_none_or(|m| {
        let q = x / m;
        (q - q.round()).abs() <= 1e-9
    })
}

fn check_string(s: &Schema, text: &str) -> bool {
    if s.min_length.is_some() || s.max_length.is_some() {
        let len = text.chars().count(); // characters, not bytes
        if s.min_length.is_some_and(|m| len < m) || s.max_length.is_some_and(|m| len > m) {
            return false;
        }
    }
    s.pattern.as_ref().is_none_or(|re| re.is_match(text))
}

fn matches_type(t: Ty, v: &Value) -> bool {
    match t {
        Ty::Null => v.is_null(),
        Ty::Boolean => v.is_boolean(),
        Ty::String => v.is_string(),
        Ty::Array => v.is_array(),
        Ty::Object => v.is_object(),
        Ty::Number => v.is_number(),
        // "integer" = a number with no fractional part, so 1.0 counts
        Ty::Integer => v.is_i64() || v.is_u64() || v.as_f64().is_some_and(|f| f.is_finite() && f.fract() == 0.0),
    }
}

/// JSON equality, where 1 == 1.0
pub(crate) fn json_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(x), Some(y)) => x == y,
            _ => match (x.as_u64(), y.as_u64()) {
                (Some(x), Some(y)) => x == y,
                _ => x.as_f64() == y.as_f64(),
            },
        },
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| json_eq(p, q)),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| json_eq(v, w)))
        }
        _ => a == b,
    }
}
