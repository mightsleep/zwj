//! The Unicode Character Database as the rules read it, and the rules as
//! an explicit machine: the reference every kernel is checked against.
//! Reads the files `fetch-ucd.sh` puts in `ucd/`.
use std::collections::{BTreeSet, HashMap};
use std::fs;

use crate::rules::*;

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Sym { pub gcb: &'static str, pub pict: bool, pub incb: &'static str }

pub const GCBS: [&str; 14] = ["Other","CR","LF","Control","Extend","ZWJ","Regional_Indicator","Prepend","SpacingMark","L","V","T","LV","LVT"];
pub const INCBS: [&str; 4] = ["None","Consonant","Extend","Linker"];

pub fn intern<'a>(s: &str, set: &[&'static str]) -> &'static str { set.iter().copied().find(|x| *x == s).unwrap_or_else(|| panic!("{s}")) }

pub fn ranges(path: &str, mut f: impl FnMut(u32, u32, Vec<String>)) {
    for line in fs::read_to_string(path).unwrap().lines() {
        let l = line.split('#').next().unwrap().trim();
        if l.is_empty() { continue; }
        let mut parts = l.split(';').map(|s| s.trim().to_string());
        let r = parts.next().unwrap();
        let (a, b) = match r.split_once("..") { Some((a, b)) => (a, b), None => (r.as_str(), r.as_str()) };
        f(u32::from_str_radix(a, 16).unwrap(), u32::from_str_radix(b, 16).unwrap(), parts.collect());
    }
}

pub fn props() -> Vec<Sym> {
    let mut gcb = vec!["Other"; 0x110000];
    let mut pict = vec![false; 0x110000];
    let mut incb = vec!["None"; 0x110000];
    ranges("ucd/GraphemeBreakProperty.txt", |a, b, p| for c in a..=b { gcb[c as usize] = intern(&p[0], &GCBS) });
    ranges("ucd/emoji-data.txt", |a, b, p| if p[0] == "Extended_Pictographic" { for c in a..=b { pict[c as usize] = true } });
    ranges("ucd/DerivedCoreProperties.txt", |a, b, p| if p[0] == "InCB" { for c in a..=b { incb[c as usize] = intern(&p[1], &INCBS) } });
    (0..0x110000).map(|c| Sym { gcb: gcb[c], pict: pict[c], incb: incb[c] }).collect()
}

// State after a character: the facts the rules can still ask about.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct St {
    pub last: &'static str, // GCB of the last char, "sot" at the start
    pub ri_odd: bool,       // an odd run of RI ends here
    pub emo: u8,            // 0, 1 = ExtPict Extend*, 2 = ExtPict Extend* ZWJ
    pub incb: u8,           // 1 = Linker InCB-Extend*
}

pub fn brk(s: St, x: Sym) -> bool {
    let l = s.last; let g = x.gcb;
    if l == "sot" { return true; }
    if l == "CR" && g == "LF" { return false; }
    if matches!(l, "Control" | "CR" | "LF") { return true; }
    if matches!(g, "Control" | "CR" | "LF") { return true; }
    if l == "L" && matches!(g, "L" | "V" | "LV" | "LVT") { return false; }
    if matches!(l, "LV" | "V") && matches!(g, "V" | "T") { return false; }
    if matches!(l, "LVT" | "T") && g == "T" { return false; }
    if matches!(g, "Extend" | "ZWJ") { return false; }
    if g == "SpacingMark" { return false; }
    if l == "Prepend" { return false; }
    if s.incb == 1 && x.incb == "Consonant" { return false; }
    if s.emo == 2 && x.pict { return false; }
    if l == "Regional_Indicator" && s.ri_odd && g == "Regional_Indicator" { return false; }
    true
}

pub fn step(s: St, x: Sym) -> St {
    let ri_odd = x.gcb == "Regional_Indicator" && !(s.last == "Regional_Indicator" && s.ri_odd);
    let emo = if x.pict { 1 } else if s.emo == 1 && x.gcb == "Extend" { 1 } else if s.emo == 1 && x.gcb == "ZWJ" { 2 } else { 0 };
    // GB9c since Unicode 17: Linker InCB-Extend* x Consonant.
    let incb = match x.incb { "Linker" => 1, "Extend" if s.incb == 1 => 1, _ => 0 };
    St { last: x.gcb, ri_odd, emo, incb }
}

/// The state before the first character.
pub const START: St = St { last: "sot", ri_odd: false, emo: 0, incb: 0 };

/// The classes the rules can tell apart, sorted: a class id is an index here.
pub fn classes(p: &[Sym]) -> Vec<Sym> { p.iter().copied().collect::<BTreeSet<_>>().into_iter().collect() }

pub fn masks(w: &[Sym]) -> Masks {
    let mut m = Masks::default();
    for (i, s) in w.iter().enumerate() {
        let b = 1u64 << i;
        let set = |x: &mut u64, c: bool| if c { *x |= b };
        set(&mut m.cr, s.gcb == "CR"); set(&mut m.lf, s.gcb == "LF"); set(&mut m.ctl, s.gcb == "Control");
        set(&mut m.ext, s.gcb == "Extend"); set(&mut m.zwj, s.gcb == "ZWJ"); set(&mut m.ri, s.gcb == "Regional_Indicator");
        set(&mut m.pre, s.gcb == "Prepend"); set(&mut m.sm, s.gcb == "SpacingMark");
        set(&mut m.l, s.gcb == "L"); set(&mut m.v, s.gcb == "V"); set(&mut m.t, s.gcb == "T");
        set(&mut m.lv, s.gcb == "LV"); set(&mut m.lvt, s.gcb == "LVT"); set(&mut m.pict, s.pict);
        set(&mut m.lnk, s.incb == "Linker"); set(&mut m.cons, s.incb == "Consonant"); set(&mut m.iext, s.incb == "Extend");
    }
    m
}

pub fn formula_breaks(syms: &[Sym]) -> Vec<bool> {
    let mut k = Carry::default();
    let mut out = Vec::with_capacity(syms.len());
    for (wi, w) in syms.chunks(64).enumerate() {
        let b = breaks(&masks(w), &mut k, wi == 0);
        out.extend((0..w.len()).map(|i| b >> i & 1 == 1));
    }
    out
}

pub fn automaton_breaks(syms: &[Sym]) -> Vec<bool> {
    let mut s = START;
    syms.iter().map(|&x| { let b = brk(s, x); s = step(s, x); b }).collect()
}

/// The tables of the classifier: class ids are the index of the symbol in
/// the sorted symbol list.
/// Layout: 17408 row ids (one per 64-block), u8 row count, rows of 64 class
/// ids, then 128 bytes: bit b of the BMP bitmap = block b is all Other, then one
/// line per class id: "GCB pict InCB".
pub fn table_bytes(p: &[Sym]) -> Vec<u8> {
    let syms = classes(p);
    let id = |s: Sym| syms.iter().position(|x| *x == s).unwrap() as u8;
    let other = id(Sym { gcb: "Other", pict: false, incb: "None" });
    let mut rows: Vec<[u8; 64]> = Vec::new();
    let mut row_of: HashMap<[u8; 64], u8> = HashMap::new();
    let mut block_row = Vec::with_capacity(0x110000 / 64);
    for b in 0..0x110000 / 64 {
        let mut r = [0u8; 64];
        for o in 0..64 { r[o] = id(p[b * 64 + o]); }
        let n = rows.len();
        let rid = *row_of.entry(r).or_insert_with(|| { rows.push(r); n as u8 });
        assert!(rows.len() <= 256);
        block_row.push(rid);
    }
    let mut bitmap = [0u8; 128];
    for b in 0..1024 { if rows[block_row[b] as usize].iter().all(|&c| c == other) { bitmap[b / 8] |= 1 << (b % 8); } }
    let mut out = block_row.clone();
    out.push(rows.len() as u8);
    for r in &rows { out.extend_from_slice(r); }
    out.extend_from_slice(&bitmap);
    for s in &syms { out.extend_from_slice(format!("{} {} {}\n", s.gcb, s.pict as u8, s.incb).as_bytes()); }
    out
}

/// The classes of the word boundaries, a class id its place here: the values of Word_Break, and after
/// them the two that are a pictograph too, which a ZWJ before one asks.
pub const WBS: [&str; 22] = ["Other", "CR", "LF", "Newline", "Extend", "ZWJ", "Format", "Regional_Indicator", "Katakana", "Hebrew_Letter", "ALetter", "Single_Quote", "Double_Quote", "MidNumLet", "MidLetter", "MidNum", "Numeric", "ExtendNumLet", "WSegSpace", "Other pictograph", "ALetter pictograph", "Other_Letter"];

/// The class of every code point for the word boundaries.
pub fn word_classes() -> Vec<u8> {
    let mut class = vec![0u8; 0x110000];
    ranges("ucd/WordBreakProperty.txt", |a, b, p| for c in a..=b { class[c as usize] = WBS.iter().position(|x| *x == p[0]).unwrap_or_else(|| panic!("{}", p[0])) as u8 });
    ranges("ucd/emoji-data.txt", |a, b, p| if p[0] == "Extended_Pictographic" { for c in a..=b {
        class[c as usize] = match WBS[class[c as usize] as usize] { "Other" => 19, "ALetter" => 20, x => panic!("a pictograph that is {x}") };
    } });
    // A letter the rules of words give no class, an ideograph, a kana, a Thai letter: a class of its own, to
    // tell the pieces that are words from those between them. The rules take it for none.
    ranges("ucd/DerivedCoreProperties.txt", |a, b, p| if p[0] == "Alphabetic" { for c in a..=b { if class[c as usize] == 0 { class[c as usize] = 21; } } });
    class
}

/// The table of the word boundaries. Layout: 17408 row ids of two bytes, the low one first, a block of 64
/// code points each, and then the rows, 64 class ids each.
pub fn word_table_bytes(class: &[u8]) -> Vec<u8> {
    let mut rows: Vec<&[u8]> = Vec::new();
    let mut row_of: HashMap<&[u8], u16> = HashMap::new();
    let mut out = Vec::new();
    for r in class.chunks(64) {
        let n = rows.len() as u16;
        let id = *row_of.entry(r).or_insert_with(|| { rows.push(r); n });
        out.extend_from_slice(&id.to_le_bytes());
    }
    for r in rows { out.extend_from_slice(r); }
    out
}
