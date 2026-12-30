//! Reading schemas (JSON Schema draft 2020-12): schema JSON -> a flat list
//! of `Schema` nodes.
//!
//! Two passes over every schema document:
//! 1. `index` walks the document and records, for every subschema location,
//!    its base URI and vocabularies, plus every identifier it declares
//!    (`$id`, `$anchor`, `$dynamicAnchor`).
//! 2. `node_at` turns a location into a `Schema` node (once per location).
//!    `$ref`s are queued and resolved afterwards, so recursive schemas work.
//!
//! A location is (document number, JSON pointer). Documents are the root
//! schema, the ones you add with `Options::resource`, and the bundled
//! metaschemas, each loaded only when something refers to it.

use crate::Eval;
use regex::Regex;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::rc::Rc;
use url::Url;

/// Index of a schema node in `Eval::nodes`.
pub(crate) type Id = usize;

// Vocabularies (groups of keywords) a schema may turn off with a custom
// metaschema's `$vocabulary`.
const V_APPLICATOR: u8 = 1;
const V_VALIDATION: u8 = 2;
const V_UNEVALUATED: u8 = 4;
const V_DEFAULT: u8 = V_APPLICATOR | V_VALIDATION | V_UNEVALUATED;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Ty {
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Array,
    Object,
}

/// A `$dynamicRef` whose target depends on the dynamic scope.
pub(crate) struct DynRef {
    /// where it points if no outer resource overrides it
    pub target: Id,
    /// the `$dynamicAnchor` name
    pub anchor: String,
}

/// One parsed schema. Every field is one keyword; `None`/empty = not present.
#[derive(Default)]
pub(crate) struct Schema {
    /// `true` / `false` used as a whole schema
    pub always: Option<bool>,
    /// `$ref` (and `$dynamicRef`s that can only go one place)
    pub refs: Vec<Id>,
    pub dyn_ref: Option<DynRef>,
    /// the schema resource (`$id` scope) this node belongs to
    pub resource: u32,

    // any kind of data
    pub types: Option<Vec<Ty>>,
    pub enum_: Option<Vec<Value>>,
    pub const_: Option<Value>,

    // numbers
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    pub exclusive_minimum: Option<f64>,
    pub exclusive_maximum: Option<f64>,
    pub multiple_of: Option<f64>,

    // strings
    pub min_length: Option<usize>,
    pub max_length: Option<usize>,
    pub pattern: Option<Regex>,

    // arrays
    pub min_items: Option<usize>,
    pub max_items: Option<usize>,
    pub unique_items: bool,
    pub prefix_items: Vec<Id>,
    pub items: Option<Id>,
    pub contains: Option<Id>,
    pub min_contains: Option<usize>,
    pub max_contains: Option<usize>,
    pub unevaluated_items: Option<Id>,

    // objects
    pub min_properties: Option<usize>,
    pub max_properties: Option<usize>,
    pub required: Vec<String>,
    pub dependent_required: Vec<(String, Vec<String>)>,
    pub properties: Vec<(String, Id)>,
    pub pattern_properties: Vec<(Regex, Id)>,
    pub additional_properties: Option<Id>,
    pub property_names: Option<Id>,
    pub dependent_schemas: Vec<(String, Id)>,
    pub unevaluated_properties: Option<Id>,

    // logic
    pub all_of: Vec<Id>,
    pub any_of: Option<Vec<Id>>,
    pub one_of: Option<Vec<Id>>,
    pub not: Option<Id>,
    pub if_: Option<Id>,
    pub then_: Option<Id>,
    pub else_: Option<Id>,
}

// ===========================================================================
// Options: the public way to build an `Eval`
// ===========================================================================

/// How to read a schema.
///
/// ```
/// use engimura::Options;
/// let other = serde_json::json!({"type": "string"});
/// let eval = Options::new()
///     .resource("https://example.com/name.json", other) // for remote `$ref`s
///     .build(&serde_json::json!({"$ref": "https://example.com/name.json"}));
/// assert!(eval.is_valid(&serde_json::json!("ok")));
/// ```
#[derive(Clone)]
pub struct Options {
    resources: Vec<(String, Value)>,
}

impl Default for Options {
    fn default() -> Self {
        Options::new()
    }
}

impl Options {
    pub fn new() -> Options {
        Options { resources: Vec::new() }
    }

    /// A schema document that `$ref`s can point to, by its URI. (Nothing
    /// is downloaded: every remote document must be added this way. The
    /// official metaschemas are already included.)
    pub fn resource(mut self, uri: &str, schema: Value) -> Options {
        self.resources.push((uri.to_string(), schema));
        self
    }

    /// Read the schema. Never fails: a `$ref` that can't be resolved
    /// becomes a schema that rejects everything.
    pub fn build(&self, schema: &Value) -> Eval {
        Builder::new(self).build(schema)
    }
}

// ===========================================================================
// The builder
// ===========================================================================

/// A schema location: (document, JSON pointer).
type Loc = (usize, String);

/// What `index` learned about one location.
#[derive(Clone)]
struct Info {
    base: Url,
    vocab: u8,
    resource: u32,
}

/// A document we can load when something refers to it.
enum Source {
    Bundled(&'static str),
    Given(Value),
}

enum RefKind {
    Ref,
    Dynamic,
}

struct Builder {
    docs: Vec<Rc<Value>>,
    /// documents that can be loaded on demand, by URI
    available: HashMap<String, Source>,
    info: HashMap<Loc, Info>,
    /// resource URI -> its location
    by_uri: HashMap<String, Loc>,
    /// "URI#name" -> location (`$anchor`, `$dynamicAnchor`)
    anchors: HashMap<String, Loc>,
    /// per resource: dynamic anchor name -> location
    dyn_anchors: Vec<HashMap<String, Loc>>,
    nodes: Vec<Schema>,
    ids: HashMap<Loc, Id>,
    /// (node, kind, the ref string, base URI) still to resolve
    pending: Vec<(Id, RefKind, String, Url)>,
}

/// The official metaschemas, bundled so `$schema` and `$ref`s to them work
/// offline. Parsed only when a schema actually refers to one.
/// (URI without fragment, document text)
pub(crate) const METASCHEMAS: &[(&str, &str)] = &[
    (
        "https://json-schema.org/draft/2020-12/meta/applicator",
        include_str!("../metaschemas/draft2020-12/meta/applicator.json"),
    ),
    (
        "https://json-schema.org/draft/2020-12/meta/content",
        include_str!("../metaschemas/draft2020-12/meta/content.json"),
    ),
    ("https://json-schema.org/draft/2020-12/meta/core", include_str!("../metaschemas/draft2020-12/meta/core.json")),
    (
        "https://json-schema.org/draft/2020-12/meta/format-annotation",
        include_str!("../metaschemas/draft2020-12/meta/format-annotation.json"),
    ),
    (
        "https://json-schema.org/draft/2020-12/meta/format-assertion",
        include_str!("../metaschemas/draft2020-12/meta/format-assertion.json"),
    ),
    (
        "https://json-schema.org/draft/2020-12/meta/meta-data",
        include_str!("../metaschemas/draft2020-12/meta/meta-data.json"),
    ),
    (
        "https://json-schema.org/draft/2020-12/meta/unevaluated",
        include_str!("../metaschemas/draft2020-12/meta/unevaluated.json"),
    ),
    (
        "https://json-schema.org/draft/2020-12/meta/validation",
        include_str!("../metaschemas/draft2020-12/meta/validation.json"),
    ),
    ("https://json-schema.org/draft/2020-12/schema", include_str!("../metaschemas/draft2020-12/schema.json")),
];

/// Default base URI for a schema without `$id`.
const DEFAULT_BASE: &str = "json-schema:///";

/// A URI as a lookup key: no fragment.
fn key(u: &Url) -> String {
    let mut u = u.clone();
    u.set_fragment(None);
    u.to_string()
}

fn parse_uri(s: &str) -> Option<Url> {
    Url::parse(s).ok()
}

impl Builder {
    fn new(opts: &Options) -> Self {
        let mut available = HashMap::new();
        for (uri, text) in METASCHEMAS {
            available.insert(uri.to_string(), Source::Bundled(text));
        }
        for (uri, v) in &opts.resources {
            if let Some(u) = parse_uri(uri) {
                available.insert(key(&u), Source::Given(v.clone()));
            }
        }
        Builder {
            docs: Vec::new(),
            available,
            info: HashMap::new(),
            by_uri: HashMap::new(),
            anchors: HashMap::new(),
            dyn_anchors: Vec::new(),
            nodes: Vec::new(),
            ids: HashMap::new(),
            pending: Vec::new(),
        }
    }

    fn build(mut self, schema: &Value) -> Eval {
        let base = Url::parse(DEFAULT_BASE).unwrap();
        let d = self.load(base, Rc::new(schema.clone()));
        let root = self.node_at(d, "");
        self.finish(root)
    }

    /// Resolve every queued `$ref`, then build the dynamic anchor tables.
    fn finish(mut self, root: Id) -> Eval {
        let mut resources: Vec<HashMap<String, Id>> = Vec::new();
        loop {
            while let Some((id, kind, r, base)) = self.pending.pop() {
                self.resolve_ref(id, kind, &r, &base);
            }
            // every dynamic anchor becomes a node (it may be reached dynamically)
            let mut added = false;
            for r in 0..self.dyn_anchors.len() {
                if resources.len() <= r {
                    resources.push(HashMap::new());
                }
                let anchors: Vec<(String, Loc)> =
                    self.dyn_anchors[r].iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                for (name, (d, p)) in anchors {
                    if !resources[r].contains_key(&name) {
                        let id = self.node_at(d, &p);
                        resources[r].insert(name, id);
                        added = true;
                    }
                }
            }
            if !added && self.pending.is_empty() {
                break;
            }
        }
        // A dynamic ref whose anchor only one resource declares always lands
        // on its static target: make it a plain ref.
        let mut declared: HashMap<&str, usize> = HashMap::new();
        for r in &resources {
            for name in r.keys() {
                *declared.entry(name.as_str()).or_default() += 1;
            }
        }
        let mut dynamic = false;
        for s in &mut self.nodes {
            if let Some(dr) = &s.dyn_ref {
                if declared.get(dr.anchor.as_str()).copied().unwrap_or(0) <= 1 {
                    let target = dr.target;
                    s.refs.push(target);
                    s.dyn_ref = None;
                } else {
                    dynamic = true;
                }
            }
        }
        Eval { nodes: self.nodes, root, resources, dynamic }
    }

    // ---- documents ------------------------------------------------------------

    /// Add a document, retrieved from `uri`, and index it.
    fn load(&mut self, uri: Url, doc: Rc<Value>) -> usize {
        let d = self.docs.len();
        self.docs.push(doc.clone());
        self.by_uri.entry(key(&uri)).or_insert((d, String::new()));
        let vocab = self.vocabularies(&doc);
        let r = self.new_resource();
        self.index(d, &doc, String::new(), &uri, vocab, r);
        d
    }

    /// Load the document for `uri` if we have it and haven't loaded it yet.
    fn load_available(&mut self, uri: &str) -> bool {
        let doc = match self.available.remove(uri) {
            None => return false,
            Some(Source::Bundled(text)) => serde_json::from_str(text).expect("bundled metaschema"),
            Some(Source::Given(v)) => v,
        };
        self.load(parse_uri(uri).unwrap(), Rc::new(doc));
        true
    }

    /// The vocabularies of a resource: all of them, unless its `$schema` is a
    /// custom metaschema whose `$vocabulary` lists only some.
    fn vocabularies(&mut self, v: &Value) -> u8 {
        let Some(Value::String(meta)) = v.get("$schema") else {
            return V_DEFAULT;
        };
        let Some(u) = parse_uri(meta) else {
            return V_DEFAULT;
        };
        let k = key(&u);
        if k == "https://json-schema.org/draft/2020-12/schema" {
            return V_DEFAULT;
        }
        if !self.by_uri.contains_key(&k) && !self.load_available(&k) {
            return V_DEFAULT;
        }
        let (d, p) = self.by_uri[&k].clone();
        let doc = self.docs[d].clone();
        let Some(Value::Object(vocab)) = doc.pointer(&p).and_then(|m| m.get("$vocabulary")) else {
            return V_DEFAULT;
        };
        let mut bits = 0;
        for name in vocab.keys() {
            bits |= match name.rsplit('/').next() {
                Some("applicator") => V_APPLICATOR,
                Some("validation") => V_VALIDATION,
                Some("unevaluated") => V_UNEVALUATED,
                _ => 0,
            };
        }
        bits
    }

    fn new_resource(&mut self) -> u32 {
        self.dyn_anchors.push(HashMap::new());
        (self.dyn_anchors.len() - 1) as u32
    }

    // ---- pass 1: index --------------------------------------------------------

    fn index(&mut self, d: usize, v: &Value, ptr: String, base: &Url, mut vocab: u8, mut res: u32) {
        let loc = (d, ptr.clone());
        let Value::Object(o) = v else {
            self.info.insert(loc, Info { base: base.clone(), vocab, resource: res });
            return;
        };
        let mut base = base.clone();
        if let Some(Ok(u)) = o.get("$id").and_then(Value::as_str).map(|id| base.join(id)) {
            let k = key(&u);
            if !ptr.is_empty() {
                // a new schema resource, maybe with its own `$schema`
                res = self.new_resource();
                if o.contains_key("$schema") {
                    vocab = self.vocabularies(v);
                }
            }
            self.by_uri.entry(k.clone()).or_insert(loc.clone());
            base = Url::parse(&k).unwrap();
        }
        if let Some(Value::String(a)) = o.get("$anchor") {
            self.anchors.insert(format!("{}#{a}", key(&base)), loc.clone());
        }
        if let Some(Value::String(a)) = o.get("$dynamicAnchor") {
            self.anchors.insert(format!("{}#{a}", key(&base)), loc.clone());
            self.dyn_anchors[res as usize].insert(a.clone(), loc.clone());
        }
        self.info.insert(loc, Info { base: base.clone(), vocab, resource: res });
        for (k, child) in o {
            let at = format!("{ptr}/{}", escape(k));
            match subschemas(k) {
                Sub::One => self.index(d, child, at, &base, vocab, res),
                Sub::List => {
                    for (i, c) in child.as_array().into_iter().flatten().enumerate() {
                        self.index(d, c, format!("{at}/{i}"), &base, vocab, res);
                    }
                }
                Sub::Map => {
                    for (name, c) in child.as_object().into_iter().flatten() {
                        if c.is_object() || c.is_boolean() {
                            self.index(d, c, format!("{at}/{}", escape(name)), &base, vocab, res);
                        }
                    }
                }
                Sub::None => {}
            }
        }
    }

    /// What we know about a location that `index` never reached (e.g. a
    /// `$ref` pointing inside an unknown keyword): its nearest indexed parent's.
    fn info_near(&self, d: usize, ptr: &str) -> Info {
        let mut p = ptr.to_string();
        loop {
            if let Some(i) = self.info.get(&(d, p.clone())) {
                return i.clone();
            }
            match p.rfind('/') {
                Some(i) => p.truncate(i),
                None => return self.info[&(d, String::new())].clone(),
            }
        }
    }

    // ---- pass 2: nodes --------------------------------------------------------

    fn false_node(&mut self) -> Id {
        self.nodes.push(Schema { always: Some(false), ..Schema::default() });
        self.nodes.len() - 1
    }

    /// The node for location (d, ptr), parsing it the first time.
    fn node_at(&mut self, d: usize, ptr: &str) -> Id {
        let loc = (d, ptr.to_string());
        if let Some(&id) = self.ids.get(&loc) {
            return id;
        }
        let doc = self.docs[d].clone();
        let Some(v) = doc.pointer(ptr) else {
            return self.false_node();
        };
        if !self.info.contains_key(&loc) {
            let i = self.info_near(d, ptr);
            self.index(d, v, ptr.to_string(), &i.base, i.vocab, i.resource);
        }
        let info = self.info[&loc].clone();
        let id = self.nodes.len();
        self.nodes.push(Schema::default());
        self.ids.insert(loc, id);
        let s = match v {
            Value::Bool(b) => Schema { always: Some(*b), ..Schema::default() },
            Value::Object(o) => self.parse(id, d, ptr, o, &info),
            _ => Schema::default(), // not a schema: accepts everything
        };
        self.nodes[id] = Schema { resource: info.resource, ..s };
        id
    }

    fn parse(&mut self, id: Id, d: usize, ptr: &str, o: &Map<String, Value>, info: &Info) -> Schema {
        let mut s = Schema::default();
        let at = |k: &str| format!("{ptr}/{}", escape(k));
        if let Some(Value::String(r)) = o.get("$ref") {
            self.pending.push((id, RefKind::Ref, r.clone(), info.base.clone()));
        }
        if let Some(Value::String(r)) = o.get("$dynamicRef") {
            self.pending.push((id, RefKind::Dynamic, r.clone(), info.base.clone()));
        }

        // ---- sub-schemas ------------------------------------------------------
        let one = |b: &mut Self, k: &str| match o.get(k) {
            Some(c) if c.is_object() || c.is_boolean() => Some(b.node_at(d, &at(k))),
            _ => None,
        };
        let list = |b: &mut Self, k: &str| -> Option<Vec<Id>> {
            let arr = o.get(k)?.as_array()?;
            Some((0..arr.len()).map(|i| b.node_at(d, &format!("{}/{i}", at(k)))).collect())
        };
        let map = |b: &mut Self, k: &str| -> Vec<(String, Id)> {
            match o.get(k) {
                Some(Value::Object(m)) => m
                    .iter()
                    .filter(|(_, c)| c.is_object() || c.is_boolean())
                    .map(|(name, _)| (name.clone(), b.node_at(d, &format!("{}/{}", at(k), escape(name)))))
                    .collect(),
                _ => Vec::new(),
            }
        };

        if info.vocab & V_APPLICATOR != 0 {
            s.not = one(self, "not");
            s.if_ = one(self, "if");
            s.then_ = one(self, "then");
            s.else_ = one(self, "else");
            s.all_of = list(self, "allOf").unwrap_or_default();
            s.any_of = list(self, "anyOf");
            s.one_of = list(self, "oneOf");
            s.prefix_items = list(self, "prefixItems").unwrap_or_default();
            s.items = one(self, "items");
            s.contains = one(self, "contains");
            s.property_names = one(self, "propertyNames");
            s.properties = map(self, "properties");
            s.additional_properties = one(self, "additionalProperties");
            s.pattern_properties = map(self, "patternProperties")
                .into_iter()
                .filter_map(|(k, id)| Some((Regex::new(&k).ok()?, id)))
                .collect();
            s.dependent_schemas = map(self, "dependentSchemas");
        }
        if info.vocab & V_UNEVALUATED != 0 {
            s.unevaluated_items = one(self, "unevaluatedItems");
            s.unevaluated_properties = one(self, "unevaluatedProperties");
        }

        // ---- plain keywords -----------------------------------------------------
        if info.vocab & V_VALIDATION != 0 {
            let num = |k: &str| o.get(k).and_then(Value::as_f64);
            let count = |k: &str| o.get(k).and_then(Value::as_f64).map(|f| f as usize);
            s.types = match o.get("type") {
                Some(Value::String(t)) => Some(parse_type(t).into_iter().collect()),
                Some(Value::Array(ts)) => Some(ts.iter().filter_map(|t| t.as_str().and_then(parse_type)).collect()),
                _ => None,
            };
            s.enum_ = o.get("enum").and_then(Value::as_array).cloned();
            s.const_ = o.get("const").cloned();

            s.minimum = num("minimum");
            s.maximum = num("maximum");
            s.exclusive_minimum = num("exclusiveMinimum");
            s.exclusive_maximum = num("exclusiveMaximum");
            s.multiple_of = num("multipleOf");

            s.min_length = count("minLength");
            s.max_length = count("maxLength");
            s.pattern = o.get("pattern").and_then(Value::as_str).and_then(|p| Regex::new(p).ok());

            s.min_items = count("minItems");
            s.max_items = count("maxItems");
            s.unique_items = o.get("uniqueItems") == Some(&Value::Bool(true));
            s.min_contains = count("minContains");
            s.max_contains = count("maxContains");

            s.min_properties = count("minProperties");
            s.max_properties = count("maxProperties");
            s.required = o.get("required").map(strings).unwrap_or_default();
            if let Some(Value::Object(m)) = o.get("dependentRequired") {
                s.dependent_required.extend(m.iter().map(|(k, v)| (k.clone(), strings(v))));
            }
        }
        s
    }

    // ---- references -----------------------------------------------------------

    /// The location `r` (relative to `base`) points to.
    fn resolve(&mut self, base: &Url, r: &str) -> Option<Loc> {
        let u = base.join(r).ok()?;
        let frag = percent_decode(u.fragment().unwrap_or(""));
        let k = key(&u);
        if !self.by_uri.contains_key(&k) {
            self.load_available(&k);
        }
        if frag.is_empty() || frag.starts_with('/') {
            let (d, p) = self.by_uri.get(&k)?.clone();
            Some((d, p + &frag))
        } else {
            self.anchors.get(&format!("{k}#{frag}")).cloned()
        }
    }

    fn resolve_ref(&mut self, id: Id, kind: RefKind, r: &str, base: &Url) {
        let Some((d, p)) = self.resolve(base, r) else {
            let f = self.false_node();
            self.nodes[id].refs.push(f);
            return;
        };
        let target = self.node_at(d, &p);
        let at = self.docs[d].clone();
        let target_json = at.pointer(&p);
        // Dynamic only if the static target itself declares the anchor
        // ("bookending"); otherwise it behaves like `$ref`.
        let anchor = match kind {
            RefKind::Ref => None,
            RefKind::Dynamic => {
                let name = r.rsplit_once('#').map(|(_, f)| percent_decode(f)).unwrap_or_default();
                let declared = target_json.and_then(|t| t.get("$dynamicAnchor")).and_then(Value::as_str);
                (!name.is_empty() && !name.starts_with('/') && declared == Some(name.as_str())).then_some(name)
            }
        };
        match anchor {
            Some(anchor) => self.nodes[id].dyn_ref = Some(DynRef { target, anchor }),
            None => self.nodes[id].refs.push(target),
        }
    }
}

/// How a keyword holds subschemas.
enum Sub {
    None,
    One,
    List,
    Map,
}

fn subschemas(k: &str) -> Sub {
    match k {
        "additionalProperties"
        | "not"
        | "items"
        | "contains"
        | "propertyNames"
        | "if"
        | "then"
        | "else"
        | "unevaluatedItems"
        | "unevaluatedProperties" => Sub::One,
        "allOf" | "anyOf" | "oneOf" | "prefixItems" => Sub::List,
        "properties" | "patternProperties" | "$defs" | "dependentSchemas" => Sub::Map,
        _ => Sub::None,
    }
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

fn parse_type(t: &str) -> Option<Ty> {
    Some(match t {
        "null" => Ty::Null,
        "boolean" => Ty::Boolean,
        "integer" => Ty::Integer,
        "number" => Ty::Number,
        "string" => Ty::String,
        "array" => Ty::Array,
        "object" => Ty::Object,
        _ => return None,
    })
}

/// JSON pointer escaping: `~` -> `~0`, `/` -> `~1`.
fn escape(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

/// "%25" -> "%", "%22" -> "\"", ... (refs are URI fragments)
fn percent_decode(s: &str) -> String {
    percent_encoding::percent_decode_str(s).decode_utf8_lossy().into_owned()
}
