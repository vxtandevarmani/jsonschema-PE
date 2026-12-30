//! The tape: JSON bytes parsed into one flat `Vec<u64>`.
//!
//! `serde_json::Value` allocates a node for every object, array and string.
//! The tape allocates nothing per value: each JSON value is a few 64-bit
//! words in a row, so generated code can read it with plain loads.
//!
//! Layout of one value (the first word is the "header": low 8 bits = tag):
//!
//! | value         | words                                                    |
//! |---------------|----------------------------------------------------------|
//! | null          | `[NULL]`                                                 |
//! | true / false  | `[TRUE]` / `[FALSE]`                                     |
//! | integer       | `[INT]`  `[i64 bits]`   (or `[UINT]` `[u64]` if > i64)    |
//! | other number  | `[FLOAT]` `[f64 bits]`                                   |
//! | string        | `[STR + bytes<<8]` `[pointer to bytes]` `[char count]`   |
//! | array         | `[ARR + count<<8]` `[total words]`  then each item       |
//! | object        | `[OBJ + count<<8]` `[total words]`  then key, value, ... |
//!
//! "total words" lets code skip a whole array/object in one step. String
//! pointers point into the input when the string has no escapes (zero copy),
//! otherwise into a side buffer holding the unescaped text.

use serde_json::{Map, Number, Value};

pub const NULL: u64 = 0;
pub const TRUE: u64 = 1;
pub const FALSE: u64 = 2;
pub const INT: u64 = 3;
pub const UINT: u64 = 4;
pub const FLOAT: u64 = 5;
pub const STR: u64 = 6;
pub const ARR: u64 = 7;
pub const OBJ: u64 = 8;

/// Same nesting limit as serde_json, so both accept the same documents.
const MAX_DEPTH: usize = 128;

#[derive(Debug, Clone, PartialEq)]
pub struct ParseError {
    pub at: usize,
    pub msg: &'static str,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid JSON at byte {}: {}", self.at, self.msg)
    }
}

impl std::error::Error for ParseError {}

/// A parsed document. Reuse one `Tape` for many documents to avoid
/// allocating: `parse` clears it first.
#[derive(Default)]
pub struct Tape {
    pub(crate) words: Vec<u64>,
    /// unescaped strings; sized up front so it never moves while parsing
    buf: Vec<u8>,
}

impl Tape {
    pub fn new() -> Self {
        Tape::default()
    }

    /// Parse `input`. Strings in the tape may point into `input`, so the tape
    /// is only meaningful while `input` is alive and unchanged.
    pub fn parse(&mut self, input: &[u8]) -> Result<(), ParseError> {
        let text = std::str::from_utf8(input).map_err(|e| ParseError { at: e.valid_up_to(), msg: "invalid UTF-8" })?;
        self.words.clear();
        self.buf.clear();
        // unescaped text is never longer than the escaped input
        self.buf.reserve(input.len());
        let mut p = Parser { s: text.as_bytes(), i: 0, words: &mut self.words, buf: &mut self.buf };
        p.value(0)?;
        p.ws();
        if p.i != p.s.len() {
            return Err(p.err("trailing characters"));
        }
        // padding, so generated code may read a word past a final small value
        self.words.extend([0, 0, 0]);
        Ok(())
    }

    /// Pointer to the root value's first word.
    pub(crate) fn root(&self) -> *const u64 {
        self.words.as_ptr()
    }

    /// Rebuild a `serde_json::Value` (used when a schema node falls back
    /// to the interpreter).
    pub fn to_value(&self) -> Value {
        unsafe { value_at(self.root()) }
    }
}

/// Words taken by the value at `p`.
pub(crate) unsafe fn size_at(p: *const u64) -> usize {
    unsafe {
        match *p & 0xff {
            NULL | TRUE | FALSE => 1,
            INT | UINT | FLOAT => 2,
            STR => 3,
            _ => *p.add(1) as usize,
        }
    }
}

pub(crate) unsafe fn str_at<'a>(p: *const u64) -> &'a str {
    unsafe {
        let len = (*p >> 8) as usize;
        let ptr = *p.add(1) as *const u8;
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len))
    }
}

/// Convert the tape value at `p` into a `serde_json::Value`.
pub(crate) unsafe fn value_at(p: *const u64) -> Value {
    unsafe {
        let hdr = *p;
        let count = (hdr >> 8) as usize;
        match hdr & 0xff {
            NULL => Value::Null,
            TRUE => Value::Bool(true),
            FALSE => Value::Bool(false),
            INT => Value::Number((*p.add(1) as i64).into()),
            UINT => Value::Number((*p.add(1)).into()),
            FLOAT => Number::from_f64(f64::from_bits(*p.add(1))).map_or(Value::Null, Value::Number),
            STR => Value::String(str_at(p).to_string()),
            ARR => {
                let mut items = Vec::with_capacity(count);
                let mut cur = p.add(2);
                for _ in 0..count {
                    items.push(value_at(cur));
                    cur = cur.add(size_at(cur));
                }
                Value::Array(items)
            }
            _ => {
                let mut map = Map::new();
                let mut cur = p.add(2);
                for _ in 0..count {
                    let key = str_at(cur).to_string();
                    let val = cur.add(3);
                    map.insert(key, value_at(val));
                    cur = val.add(size_at(val));
                }
                Value::Object(map)
            }
        }
    }
}

// ===========================================================================
// The parser: one pass, recursive descent
// ===========================================================================

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    words: &'a mut Vec<u64>,
    buf: &'a mut Vec<u8>,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: &'static str) -> ParseError {
        ParseError { at: self.i, msg }
    }

    fn ws(&mut self) {
        while let Some(b' ' | b'\n' | b'\r' | b'\t') = self.s.get(self.i) {
            self.i += 1;
        }
    }

    fn literal(&mut self, word: &[u8], tag: u64) -> Result<(), ParseError> {
        if self.s[self.i..].starts_with(word) {
            self.i += word.len();
            self.words.push(tag);
            Ok(())
        } else {
            Err(self.err("expected a value"))
        }
    }

    fn value(&mut self, depth: usize) -> Result<(), ParseError> {
        self.ws();
        match self.s.get(self.i) {
            None => Err(self.err("unexpected end of input")),
            Some(b'n') => self.literal(b"null", NULL),
            Some(b't') => self.literal(b"true", TRUE),
            Some(b'f') => self.literal(b"false", FALSE),
            Some(b'"') => self.string(),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(b'[') => self.array(depth + 1),
            Some(b'{') => self.object(depth + 1),
            _ => Err(self.err("expected a value")),
        }
    }

    fn array(&mut self, depth: usize) -> Result<(), ParseError> {
        if depth > MAX_DEPTH {
            return Err(self.err("too deeply nested"));
        }
        self.i += 1; // '['
        let at = self.words.len();
        self.words.extend([0, 0]); // header + size, filled in at the end
        let mut count = 0u64;
        self.ws();
        if self.s.get(self.i) == Some(&b']') {
            self.i += 1;
        } else {
            loop {
                self.value(depth)?;
                count += 1;
                self.ws();
                match self.s.get(self.i) {
                    Some(b',') => self.i += 1,
                    Some(b']') => {
                        self.i += 1;
                        break;
                    }
                    _ => return Err(self.err("expected ',' or ']'")),
                }
            }
        }
        self.words[at] = ARR | count << 8;
        self.words[at + 1] = (self.words.len() - at) as u64;
        Ok(())
    }

    fn object(&mut self, depth: usize) -> Result<(), ParseError> {
        if depth > MAX_DEPTH {
            return Err(self.err("too deeply nested"));
        }
        self.i += 1; // '{'
        let at = self.words.len();
        self.words.extend([0, 0]);
        let mut count = 0u64;
        self.ws();
        if self.s.get(self.i) == Some(&b'}') {
            self.i += 1;
        } else {
            loop {
                self.ws();
                if self.s.get(self.i) != Some(&b'"') {
                    return Err(self.err("expected a key"));
                }
                self.string()?;
                self.ws();
                if self.s.get(self.i) != Some(&b':') {
                    return Err(self.err("expected ':'"));
                }
                self.i += 1;
                self.value(depth)?;
                count += 1;
                self.ws();
                match self.s.get(self.i) {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        break;
                    }
                    _ => return Err(self.err("expected ',' or '}'")),
                }
            }
        }
        self.words[at] = OBJ | count << 8;
        self.words[at + 1] = (self.words.len() - at) as u64;
        Ok(())
    }

    fn string(&mut self) -> Result<(), ParseError> {
        self.i += 1; // opening quote
        let start = self.i;
        let mut chars = 0u64;
        // fast path: no escapes, point straight into the input
        loop {
            match self.s.get(self.i) {
                None => return Err(self.err("unterminated string")),
                Some(b'"') => {
                    let ptr = self.s[start..].as_ptr() as u64;
                    self.words.extend([STR | ((self.i - start) as u64) << 8, ptr, chars]);
                    self.i += 1;
                    return Ok(());
                }
                Some(b'\\') => break,
                Some(&b) if b < 0x20 => return Err(self.err("control character in string")),
                Some(&b) => {
                    chars += (b & 0xC0 != 0x80) as u64; // count UTF-8 lead bytes
                    self.i += 1;
                }
            }
        }
        // slow path: copy into the side buffer, decoding escapes
        let out_start = self.buf.len();
        self.buf.extend_from_slice(&self.s[start..self.i]);
        loop {
            match self.s.get(self.i) {
                None => return Err(self.err("unterminated string")),
                Some(b'"') => {
                    self.i += 1;
                    break;
                }
                Some(b'\\') => {
                    self.i += 1;
                    let c = match self.s.get(self.i) {
                        Some(b'"') => '"',
                        Some(b'\\') => '\\',
                        Some(b'/') => '/',
                        Some(b'b') => '\u{8}',
                        Some(b'f') => '\u{c}',
                        Some(b'n') => '\n',
                        Some(b'r') => '\r',
                        Some(b't') => '\t',
                        Some(b'u') => self.unicode_escape()?,
                        _ => return Err(self.err("invalid escape")),
                    };
                    self.i += 1;
                    let mut tmp = [0u8; 4];
                    self.buf.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
                    chars += 1;
                }
                Some(&b) if b < 0x20 => return Err(self.err("control character in string")),
                Some(&b) => {
                    chars += (b & 0xC0 != 0x80) as u64;
                    self.buf.push(b);
                    self.i += 1;
                }
            }
        }
        debug_assert!(self.buf.len() <= self.buf.capacity()); // never reallocated
        let ptr = self.buf[out_start..].as_ptr() as u64;
        self.words.extend([STR | ((self.buf.len() - out_start) as u64) << 8, ptr, chars]);
        Ok(())
    }

    /// `\uXXXX` (self.i is at the 'u'); leaves self.i on the last hex digit.
    fn unicode_escape(&mut self) -> Result<char, ParseError> {
        let hex4 = |p: &mut Self| -> Result<u32, ParseError> {
            let digits = p.s.get(p.i + 1..p.i + 5).ok_or_else(|| p.err("truncated \\u escape"))?;
            let txt = std::str::from_utf8(digits).map_err(|_| p.err("invalid \\u escape"))?;
            let v = u32::from_str_radix(txt, 16).map_err(|_| p.err("invalid \\u escape"))?;
            p.i += 4;
            Ok(v)
        };
        let hi = hex4(self)?;
        if (0xD800..0xDC00).contains(&hi) {
            // a surrogate pair: must be followed by \uDC00..\uDFFF
            if self.s.get(self.i + 1..self.i + 3) != Some(b"\\u") {
                return Err(self.err("lone surrogate"));
            }
            self.i += 2;
            let lo = hex4(self)?;
            if !(0xDC00..0xE000).contains(&lo) {
                return Err(self.err("invalid surrogate pair"));
            }
            let c = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
            return char::from_u32(c).ok_or_else(|| self.err("invalid code point"));
        }
        char::from_u32(hi).ok_or_else(|| self.err("lone surrogate"))
    }

    fn number(&mut self) -> Result<(), ParseError> {
        let start = self.i;
        let neg = self.s[self.i] == b'-';
        if neg {
            self.i += 1;
        }
        let digits = |p: &mut Self| {
            let from = p.i;
            while p.s.get(p.i).is_some_and(u8::is_ascii_digit) {
                p.i += 1;
            }
            p.i - from
        };
        let int_start = self.i;
        let n = digits(self);
        if n == 0 || (n > 1 && self.s[int_start] == b'0') {
            return Err(self.err("invalid number"));
        }
        let mut is_int = true;
        if self.s.get(self.i) == Some(&b'.') {
            self.i += 1;
            if digits(self) == 0 {
                return Err(self.err("invalid number"));
            }
            is_int = false;
        }
        if let Some(b'e' | b'E') = self.s.get(self.i) {
            self.i += 1;
            if let Some(b'+' | b'-') = self.s.get(self.i) {
                self.i += 1;
            }
            if digits(self) == 0 {
                return Err(self.err("invalid number"));
            }
            is_int = false;
        }
        let text = unsafe { std::str::from_utf8_unchecked(&self.s[start..self.i]) };
        if is_int {
            // exact integers when they fit, like serde_json
            let magnitude = text[neg as usize..]
                .bytes()
                .try_fold(0u64, |acc, d| acc.checked_mul(10)?.checked_add((d - b'0') as u64));
            match (neg, magnitude) {
                (false, Some(u)) if u <= i64::MAX as u64 => {
                    self.words.extend([INT, u]);
                    return Ok(());
                }
                (false, Some(u)) => {
                    self.words.extend([UINT, u]);
                    return Ok(());
                }
                (true, Some(u)) if u <= i64::MAX as u64 + 1 => {
                    self.words.extend([INT, (u as i64).wrapping_neg() as u64]);
                    return Ok(());
                }
                _ => {} // too big: fall through to f64, as serde_json does
            }
        }
        let f: f64 = text.parse().map_err(|_| self.err("invalid number"))?;
        if !f.is_finite() {
            return Err(self.err("number out of range"));
        }
        self.words.extend([FLOAT, f.to_bits()]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn roundtrip(text: &str) -> Value {
        let mut t = Tape::new();
        t.parse(text.as_bytes()).unwrap();
        t.to_value()
    }

    #[test]
    fn parses_like_serde() {
        for text in [
            r#"{"a": [1, -2, 3.5, 1e3, true, false, null], "b": {"c": "d\n\u00e9\ud83d\ude00"}}"#,
            r#"[18446744073709551615, -9223372036854775808, 18446744073709551616, 0.1]"#,
            r#""""#,
            r#"  [ ] "#,
            r#"{}"#,
        ] {
            let ours = roundtrip(text);
            let serde: Value = serde_json::from_str(text).unwrap();
            assert_eq!(ours, serde, "{text}");
        }
    }

    #[test]
    fn counts_characters() {
        let mut t = Tape::new();
        t.parse("\"a😀é\\n\"".as_bytes()).unwrap();
        assert_eq!(t.words[2], 4);
        assert_eq!(t.to_value(), json!("a😀é\n"));
    }

    #[test]
    fn rejects_bad_json() {
        for text in
            ["", "[1,]", "{\"a\"}", "01", "1.", "-", "\"abc", "[1] x", "{1: 2}", "\"\\x\"", "nul", "\"\\ud800\""]
        {
            let mut t = Tape::new();
            assert!(t.parse(text.as_bytes()).is_err(), "should reject {text:?}");
            assert!(serde_json::from_str::<Value>(text).is_err(), "serde accepts {text:?}?");
        }
    }
}
