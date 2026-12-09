//! The pass before the first. Most classes break on both sides whatever
//! stands next to them: letters, ideographs, syllables, a pictograph alone.
//! Where every code point of a chunk is one of those, the boundaries are
//! the code point starts and nothing else is worth computing. ASCII is the
//! cheapest case of it, not a case of its own.
//!
//! The question is a bit a code point, asked from the lead byte forward,
//! and most of the time the lead byte answers it: D0 and D1 are Cyrillic
//! letters, E4 to E9 ideographs, EB and EC syllables. What it leaves has a
//! table of every bit for the two-byte code points; for the three-byte
//! ones a bit a block of 64, set where the whole block breaks always, and
//! for eight of the blocks that are mixed a bit a code point. Those eight
//! are found the way a byte is found in a set by its two nibbles, with the
//! three bytes of the code point for nibbles: each byte looks up the
//! blocks it could belong to, and the code point breaks always where the
//! three agree on one. Nothing is kept from one chunk to the next.
//!
//! An emoji is the other text the rules have little to say of. What joins
//! in it is a joiner between two pictographs, with Extend before the joiner,
//! and every second regional indicator; nothing else of it reaches past the
//! code point before. Both are bits of a chunk: the first a sum that carries
//! from a pictograph through the Extend onto the joiner, the second the odd
//! places of the runs. A chunk the tables above leave, for a joiner, an
//! indicator, a skin tone, an enclosing mark or a tag, is done so, in a loop
//! of its own; where an emoji lies over two chunks the text is read back.

use crate::classify::Tables;
use core::arch::x86_64::*;
use hakmem::Bits;

/// A code point is plain where it breaks on both sides always and, from
/// U+0800 up, is no control; a mark where nothing but a control can stand
/// before it and break. `lead`: by the low six bits of a lead byte,
/// whether all under it is plain. `two`, `e0`: a bit a code point of
/// U+0000..07FF and of U+0800..0FFF, plain; in `two_marks` and `e0_marks`
/// a mark, in `two_ctl` a control. `bmp`, `sup`: a bit a block of 64,
/// plain, for the three-byte code points and for U+10000..1FFFF.
/// `in_lead`, `in_second`, `in_last`: by the low six bits of each byte of a
/// three-byte code point, which of the eight mixed blocks it can be in; in
/// the last, where it is plain there, and in `in_last_marks` a mark. `han`:
/// planes 2 and 3 are plain, all of them. `marks`: per class id, the marks
/// and the linkers, those that are marks and those that are not.
/// `e0_props`: a byte a code point of U+0800..0FFF, the bits `PLAIN` to
/// `CHAIN`: all the rules can ask of it in a text with no ZWJ, regional
/// indicator, Prepend or Jamo. `emoji`: by
/// the low six bits of each of four bytes, which of `BOXES` the code point
/// that starts there can be in. `sure`: the pictographs of U+2000..2FFF
/// and of U+1F000..1FFFF, where an emoji has them. Each is 64 blocks with
/// fewer than 32 different rows of 64 bits among them: 64 bytes that name
/// the row of a block, eight times its number, and the rows. `pict`,
/// `ext`: a bit a code point, a pictograph and an Extend; asked one code
/// point at a time, of what `sure` does not settle.
pub struct Plain {
    pub lead: u64, pub two: [u8; 256], pub two_marks: [u8; 256], pub two_ctl: [u8; 256], pub e0: [u8; 256], pub e0_marks: [u8; 256], pub e0_props: [u8; 2048], pub bmp: [u8; 128], pub sup: [u8; 128],
    pub in_lead: [u8; 64], pub in_second: [u8; 64], pub in_last: [u8; 64], pub in_last_marks: [u8; 64], pub han: bool, pub marks: Vec<bool>,
    pub emoji: [u8; 256], pub sure: [[u8; 320]; 2], pub pict: Vec<u64>, pub ext: Vec<u64>,
}

/// Bits of `Plain::e0_props`: plain; a mark; a linker that is a mark; a
/// consonant; and what a conjunct runs through to its consonant, the
/// linkers and the marks that do not end it.
pub const PLAIN: u8 = 1;
pub const MARK: u8 = 2;
pub const LINK: u8 = 4;
pub const CONS: u8 = 8;
pub const CHAIN: u8 = 16;

/// A slice without its length: indexing is not checked.
struct Raw<T>(*mut T);
impl<T> Raw<T> { fn as_ptr(&self) -> *const T { self.0 } }
impl<T> std::ops::Index<usize> for Raw<T> { type Output = T; #[inline(always)] fn index(&self, i: usize) -> &T { unsafe { &*self.0.add(i) } } }
impl<T> std::ops::IndexMut<usize> for Raw<T> { #[inline(always)] fn index_mut(&mut self, i: usize) -> &mut T { unsafe { &mut *self.0.add(i) } } }

/// Whether a conjunct is open at the first code point from byte `p` of
/// `buf` on: a linker before it, and nothing since but marks that keep it
/// open. Told from the code points under E0 alone: a chunk the scout took
/// has no linker of another lead.
fn open_before(q: &Plain, buf: &[u8], p: usize) -> bool {
    let cont = |i: usize| (buf[i] as i8) < -64;
    let mut j = p;
    while cont(j) { j += 1; }
    loop {
        if j <= 4 { return false; }
        let mut k = j - 1;
        while cont(k) { k -= 1; }
        if buf[k] != 0xE0 { return false; }
        let props = q.e0_props[(buf[k + 1] as usize & 0x1F) << 6 | (buf[k + 2] as usize & 0x3F)];
        if props & LINK != 0 { return true; }
        if props & CHAIN == 0 { return false; }
        j = k;
    }
}

/// The mixed three-byte blocks outside E0 that are looked up by the three
/// bytes, a bit each: punctuation and its format controls, CJK punctuation,
/// the kana with their voicing marks, the variation selectors, halfwidth
/// forms, the last syllables. Which eight is a guess at what text is
/// written in; nothing in the tables says it.
pub const MIXED: [usize; 8] = [0x2000, 0x2040, 0x3000, 0x3080, 0xD780, 0xFE00, 0xFEC0, 0xFF80];

/// What an emoji is spelled with besides pictographs and U+FE0F, which the
/// tables above know, a bit each: the joiner; the regional indicators and
/// the pictographs below them in their block; the skin tones and the
/// pictographs below them; the enclosing marks a keycap is made with; the
/// tags. Each is a range of last bytes under the same bytes before.
pub const BOXES: [(usize, usize, Kind); 8] = [
    (0x200D, 0x200D, Kind::Joiner), (0x1F1E6, 0x1F1FF, Kind::Flag), (0x1F1C0, 0x1F1E5, Kind::Plain), (0x1F3FB, 0x1F3FF, Kind::Extend),
    (0x1F3C0, 0x1F3FA, Kind::Plain), (0x20D0, 0x20F0, Kind::Extend), (0xE0020, 0xE003F, Kind::Extend), (0xE0040, 0xE007F, Kind::Extend),
];
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind { Joiner, Flag, Extend, Plain }
/// The bits of the boxes of a kind.
const fn of(kind: Kind) -> u8 {
    let (mut g, mut m) = (0, 0);
    while g < 8 { if BOXES[g].2 as u8 == kind as u8 { m |= 1 << g; } g += 1; }
    m
}

/// The code point that starts at byte `k` of `buf`.
#[inline(always)]
fn at(buf: &[u8], k: usize) -> usize {
    let (b, c) = (buf[k] as usize, |i: usize| buf[k + i] as usize & 63);
    match b { 0..0x80 => b, 0x80..0xE0 => (b & 31) << 6 | c(1), 0xE0..0xF0 => (b & 15) << 12 | c(1) << 6 | c(2), _ => (b & 7) << 18 | c(1) << 12 | c(2) << 6 | c(3) }
}

/// GB11 for the code point at byte `a` of `buf`, which a ZWJ stands before:
/// it is a pictograph, and before the ZWJ are Extend and then a pictograph.
/// Asked of the text, not of a chunk: a chunk hands the next nothing. Inline: a call
/// from the third loop is paid in the vectors it holds.
#[inline(always)]
fn after_zwj(q: &Plain, buf: &[u8], a: usize) -> bool {
    let has = |m: &[u64], cp: usize| m[cp >> 6] >> (cp & 63) & 1 == 1;
    if !has(&q.pict, at(buf, a)) { return false; }
    let mut j = a - 3;
    loop {
        // Before the text is no pictograph, whatever the bytes there are.
        if j <= 4 { return false; }
        let mut k = j - 1;
        while (buf[k] as i8) < -64 { k -= 1; }
        let cp = at(buf, k);
        if has(&q.pict, cp) { return true; }
        if !has(&q.ext, cp) { return false; }
        j = k;
    }
}

/// Whether the regional indicators that end at byte `j` of `buf` are an odd
/// number; `None` past as many as the scout will count for one chunk.
fn flags_before(buf: &[u8], mut j: usize) -> Option<bool> {
    for n in 0..64 {
        if j < 8 || buf[j - 4] != 0xF0 || buf[j - 3] != 0x9F || buf[j - 2] != 0x87 || buf[j - 1] < 0xA6 { return Some(n & 1 == 1); }
        j -= 4;
    }
    None
}

/// Per class id: whether it breaks on both sides whatever stands there,
/// which is every class no rule joins and no scan reads. CR and LF count:
/// the scout takes the one pair back itself.
pub fn always(t: &Tables) -> Vec<bool> {
    t.names.iter().map(|n| {
        let f: Vec<&str> = n.split(' ').collect();
        !matches!(f[0], "Extend" | "ZWJ" | "SpacingMark" | "Prepend" | "L" | "V" | "T" | "Regional_Indicator") && f[2] != "Linker"
    }).collect()
}

/// Per class id: whether it is a mark, GB9 and GB9a and nothing else. No
/// scan starts or ends on one: the linkers and ZWJ are not marks.
pub fn marks(t: &Tables) -> Vec<bool> {
    t.names.iter().map(|n| {
        let f: Vec<&str> = n.split(' ').collect();
        matches!(f[0], "Extend" | "SpacingMark") && f[2] != "Linker"
    }).collect()
}

/// The tables of the scout, from the class names of the tables.
pub fn plain(t: &Tables) -> Plain {
    let (always, marks) = (always(t), marks(t));
    let cls = |cp: usize| t.rows[t.block_row[cp >> 6] as usize][cp & 63] as usize;
    // A mark after a control breaks. The scout looks for the controls of one
    // and two bytes where it meets a mark; the longer ones are not plain.
    let ctl: Vec<bool> = t.names.iter().map(|n| n.starts_with("Control")).collect();
    let bits = |f: &dyn Fn(usize) -> bool| -> Vec<u64> { (0..0x110000 / 64).map(|b| (0..64).fold(0u64, |m, i| m | (f(64 * b + i) as u64) << i)).collect() };
    let (plains, marked, ctls) = (bits(&|cp| always[cls(cp)] && !(cp >= 0x800 && ctl[cls(cp)])), bits(&|cp| marks[cls(cp)]), bits(&|cp| ctl[cls(cp)]));
    let pure = |b: usize| plains[b] == !0;
    let mut p = Plain {
        lead: 0, two: [0; 256], two_marks: [0; 256], two_ctl: [0; 256], e0: [0; 256], e0_marks: [0; 256], e0_props: [0; 2048], bmp: [0; 128], sup: [0; 128],
        in_lead: [0; 64], in_second: [0; 64], in_last: [0; 64], in_last_marks: [0; 64], han: false, marks: Vec::new(), emoji: [0; 256], sure: [[0; 320]; 2], pict: Vec::new(), ext: Vec::new(),
    };
    for b in 0..32 {
        p.two[8 * b..8 * b + 8].copy_from_slice(&plains[b].to_le_bytes());
        p.two_marks[8 * b..8 * b + 8].copy_from_slice(&marked[b].to_le_bytes());
        p.two_ctl[8 * b..8 * b + 8].copy_from_slice(&ctls[b].to_le_bytes());
        p.e0[8 * b..8 * b + 8].copy_from_slice(&plains[32 + b].to_le_bytes());
        p.e0_marks[8 * b..8 * b + 8].copy_from_slice(&marked[32 + b].to_le_bytes());
        for i in 0..64 {
            let n = &t.names[cls(0x800 + 64 * b + i)];
            p.e0_props[64 * b + i] = (plains[32 + b] >> i & 1) as u8 * PLAIN | (marked[32 + b] >> i & 1) as u8 * MARK | (n == "Extend 0 Linker") as u8 * LINK
                | n.ends_with(" Consonant") as u8 * CONS | (n.starts_with("Extend ") && matches!(n.split(' ').nth(2), Some("Extend" | "Linker"))) as u8 * CHAIN;
        }
    }
    for b in 0..1024 {
        p.bmp[b >> 3] |= (pure(b) as u8) << (b & 7);
        p.sup[b >> 3] |= (pure(0x400 + b) as u8) << (b & 7);
    }
    // What the lead byte settles alone, by its low six bits: a two-byte lead is
    // its block, a three-byte one 64 blocks, a four-byte one 4096.
    let all = |r: core::ops::Range<usize>| r.into_iter().all(pure);
    for b in 2..32 { p.lead |= (all(b..b + 1) as u64) << b; }
    for i in 0..16 { p.lead |= (all((i << 6).max(32)..(i + 1) << 6) as u64) << (32 + i); }
    p.han = all(0x800..0x1000);
    for i in 0..5 { p.lead |= (all((i << 12).max(0x400)..((i + 1) << 12).min(0x4400)) as u64) << (48 + i); }
    for (g, b) in MIXED.into_iter().map(|cp| cp >> 6).enumerate() {
        p.in_lead[32 + (b >> 6)] |= 1 << g;
        p.in_second[b & 63] |= 1 << g;
        for i in 0..64 {
            p.in_last[i] |= ((plains[b] >> i & 1) as u8) << g;
            p.in_last_marks[i] |= ((marked[b] >> i & 1) as u8) << g;
        }
    }
    // What a stretch is not entered after: a scan runs through these. A linker is one whatever
    // else it is: three of them are letters and no marks.
    let (gcb, incb) = (|k: usize| t.names[k].split(' ').next().unwrap(), |k: usize| t.names[k].split(' ').nth(2).unwrap());
    p.marks = (0..marks.len()).map(|k| marks[k] || incb(k) == "Linker" || matches!(gcb(k), "ZWJ" | "Regional_Indicator")).collect();
    // By class id, as above: a name is not read a code point.
    let class = |f: &dyn Fn(usize) -> bool| -> Vec<bool> { (0..t.names.len()).map(f).collect() };
    let (pict, ext, zwj, flag) = (class(&|k| t.names[k].split(' ').nth(1) == Some("1")), class(&|k| gcb(k) == "Extend"), class(&|k| gcb(k) == "ZWJ"), class(&|k| gcb(k) == "Regional_Indicator"));
    // One walk over the rows for both, and for how many joiners and indicators there are.
    (p.pict, p.ext) = (vec![0; 0x110000 / 64], vec![0; 0x110000 / 64]);
    let (mut zwjs, mut flags) = (0, 0);
    for (b, row) in t.block_row.iter().map(|&r| &t.rows[r as usize]).enumerate().take(0x110000 / 64) {
        for (i, &k) in row.iter().enumerate() {
            p.pict[b] |= (pict[k as usize] as u64) << i;
            p.ext[b] |= (ext[k as usize] as u64) << i;
            zwjs += zwj[k as usize] as usize;
            flags += flag[k as usize] as usize;
        }
    }
    for (g, (lo, hi, kind)) in BOXES.into_iter().enumerate() {
        let utf8 = |cp: usize| { let mut b = [0u8; 4]; let n = char::from_u32(cp as u32).unwrap().encode_utf8(&mut b).len(); (b, n) };
        let ((a, n), (z, _)) = (utf8(lo), utf8(hi));
        assert!(a[..n - 1] == z[..n - 1], "a box is one run of last bytes");
        for i in 0..4 {
            // Past the end of a code point of three bytes any byte may stand.
            let set = if i + 1 == n { (a[i] & 63)..=(z[i] & 63) } else if i < n { (a[i] & 63)..=(a[i] & 63) } else { 0..=63 };
            for b in set { p.emoji[64 * i + b as usize] |= 1 << g; }
        }
        // A box is what the tables say it is, and no joiner or indicator is outside one.
        for k in (lo..=hi).map(cls) {
            assert!(match kind { Kind::Joiner => zwj[k], Kind::Flag => flag[k], Kind::Extend => marks[k] && ext[k], Kind::Plain => always[k] });
        }
    }
    // The pictographs a lookup is sure of: the rows of 64 blocks, each row once. A block
    // whose row is one too many gets the empty row, and its pictographs are asked for.
    for (tab, from) in p.sure.iter_mut().zip([0x2000 / 64, 0x1F000 / 64]) {
        let mut rows = vec![0u64];
        for b in 0..64 {
            let row = p.pict[from + b];
            let id = rows.iter().position(|&r| r == row).unwrap_or_else(|| if rows.len() < 32 { rows.push(row); rows.len() - 1 } else { 0 });
            tab[b] = 8 * id as u8;
            tab[64 + 8 * id..72 + 8 * id].copy_from_slice(&rows[id].to_le_bytes());
        }
    }
    // The marks the scout has tables for are Extend, those under E0 apart: GB11 runs through them.
    for cp in (0..0x800).chain(MIXED.into_iter().flat_map(|b| b..b + 64)) { assert!(!marks[cls(cp)] || ext[cls(cp)], "U+{cp:04X}"); }
    let count = |kind: Kind| BOXES.iter().filter(|b| b.2 == kind).map(|b| b.1 - b.0 + 1).sum::<usize>();
    assert!(zwjs == count(Kind::Joiner) && flags == count(Kind::Flag));
    p
}

/// The third loop of the scout over a word of chunks, the chunks `emo` of
/// those from `base`: chunks with a joiner, a regional indicator or an
/// Extend the tables of the first loop do not have. Returns the ones it
/// took. The rules that are left to it ask for a pictograph on both sides
/// of a joiner and for the parity of a run of indicators. Both are asked of
/// the text where they come up, the first one code point at a time: no
/// chunk hands the next anything.
///
/// The classes are compared for nowhere: a compare waits for the mask of
/// the compare before it, and a chain of them is the cost of the chunk.
/// Every lookup here starts from the bytes.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn emoji(q: &Plain, text: &[u8], base: usize, to: usize, mut emo: u64, bounds: *mut u64, told: *const [u64; 2]) -> u64 {
    unsafe {
        let (buf, mut bounds) = (Raw(text.as_ptr() as *mut u8), Raw(bounds));
        let zwj_at = |j: usize| buf[j] == 0xE2 && buf[j + 1] == 0x80 && buf[j + 2] == 0x8D;
        // A joiner that ends the word before: its pictograph may be in a chunk that is
        // plain without this loop, which the chunk with the joiner cannot reach.
        if base > 0 && emo & 1 == 0 {
            for a in 0..3 { if zwj_at(1 + 64 * base + a) && after_zwj(q, text, 4 + 64 * base + a) { bounds[base] &= !(1 << a); } }
        }
        if emo == 0 { return 0; }
        let ld = |p: usize| _mm512_loadu_si512(buf.as_ptr().add(p) as *const _);
        let tab = |a: &[u8], i: usize| _mm512_loadu_si512(a.as_ptr().add(64 * i) as *const _);
        let boxes = [tab(&q.emoji, 0), tab(&q.emoji, 1), tab(&q.emoji, 2), tab(&q.emoji, 3)];
        // A bit of a row: the row of the block, and of its eight bytes the one the low six
        // bits of the last byte of the code point ask for.
        let offs = _mm512_set1_epi64(0x3830_2820_1810_0800);
        macro_rules! row { ($block:expr, $last:expr, $a:expr, $m:expr) => {{
            let (last, a): (__m512i, &[u8; 320]) = ($last, $a);
            let idx = _mm512_ternarylogic_epi32(_mm512_permutexvar_epi8($block, tab(a, 0)), _mm512_srli_epi16(last, 3), _mm512_set1_epi8(7), 0xF8);
            let at = |i: usize| _mm512_loadu_si512(a.as_ptr().add(64 + 64 * i) as *const _);
            let bytes = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(at(0), idx, at(1)), _mm512_movepi8_mask(idx), _mm512_permutex2var_epi8(at(2), idx, at(3)));
            _mm512_mask_bitshuffle_epi64_mask($m, bytes, _mm512_ternarylogic_epi32(last, _mm512_set1_epi8(7), offs, 0xEA))
        }} }
        let mut taken = 0u64;
        while emo != 0 {
            let i = emo.trailing_zeros() as usize;
            emo &= emo - 1;
            let (c, p) = (base + i, 4 + 64 * (base + i));
            let (v0, v1, v2, v3) = (ld(p), ld(p + 1), ld(p + 2), ld(p + 3));
            let [unknown, join] = told.add(i).read();
            // The leads the tables do not know: each of the four bytes names the boxes the
            // code point can be in.
            let found = _mm512_and_si512(
                _mm512_and_si512(_mm512_permutexvar_epi8(v0, boxes[0]), _mm512_permutexvar_epi8(v1, boxes[1])),
                _mm512_and_si512(_mm512_permutexvar_epi8(v2, boxes[2]), _mm512_permutexvar_epi8(v3, boxes[3])));
            // In none: the chunk is left to the three passes.
            if _mm512_mask_testn_epi8_mask(unknown, found, found) != 0 { continue; }
            let kind = |k: Kind| _mm512_mask_test_epi8_mask(unknown, found, _mm512_set1_epi8(of(k) as i8));
            let (zw, ri, ext) = (kind(Kind::Joiner), kind(Kind::Flag), kind(Kind::Extend));
            let k0 = _mm512_cmplt_epi8_mask(v0, _mm512_set1_epi8(-64));
            let e0 = _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0xE0u8 as i8));
            // GB9 and GB9a. A chunk of nothing but what a scan runs through is left to the
            // three passes, as in the first loop: what it says does not hang on what it was
            // handed, but it hands that on, a conjunct with it, and the chunk after does
            // not look behind a chunk that was taken.
            let (st, stuck) = (!k0, join | ext | zw);
            if st & !stuck == 0 { continue; }
            let first = st.trailing_zeros() as usize;
            let mut gone = 0u64;
            // GB11, from a pictograph through the bytes of Extend onto a joiner and to the
            // code point after it, with one sum for the way there as GB9c has in the second
            // loop. It is done twice. Once with the pictographs a lookup is sure of, and no
            // more: what that joins is joined. Once with every lead that could be one, a
            // chain that may come into the chunk and a joiner that may end the chunk before:
            // what that does not join is not. Where the two differ the text is asked, one
            // code point at a time, and it is seldom: a pictograph the lookup does not have,
            // or an emoji that two chunks share. Asking first is a chain of loads a joiner,
            // and the chunks wait for one another on it.
            let armed = zwj_at(p + first - 3);
            if zw != 0 || armed {
                let leads = _mm512_movepi8_mask(v0) & !k0;
                // Three bytes under E2 and four under F0 9F. The marks of the tables are Extend
                // but under E0: there nothing is sure.
                let three = _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0xE2u8 as i8));
                let four = _mm512_mask_cmpeq_epi8_mask(_mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0xF0u8 as i8)), v1, _mm512_set1_epi8(0x9Fu8 as i8));
                let sure = if e0 == 0 { row!(v1, v2, &q.sure[0], three) | row!(v2, v3, &q.sure[1], four) } else { 0 };
                let (may, run) = (leads & !(stuck | ri), k0 | join | ext);
                let joined = ((sure | run).wrapping_add(sure) & zw) << 3 & sure;
                let mut asked = (((may | run).wrapping_add(may).wrapping_add(1) & zw) << 3 | (armed as u64) << first) & may & !joined;
                gone = joined;
                while asked != 0 {
                    let a = asked.trailing_zeros() as usize;
                    asked &= asked - 1;
                    gone |= (after_zwj(q, text, p + a) as u64) << a;
                }
            }
            // A joiner that ends the chunk: the next may be plain without this loop. If it
            // is not, it takes the same bit away again.
            if zw >> 61 != 0 && i < 63 && c + 1 < to {
                let a = (zw >> 61).trailing_zeros() as usize;
                if after_zwj(q, text, p + 64 + a) { bounds[c + 1] &= !(1 << a); }
            }
            // GB12 and GB13: every second of a run of indicators, counted among the code
            // points. A run that comes into the chunk is counted back in the text.
            if ri != 0 {
                let mut odd = false;
                if ri >> first & 1 != 0 {
                    let Some(o) = flags_before(text, p + first) else { continue };
                    odd = o;
                }
                gone |= _pdep_u64(_pext_u64(ri, st).odd_in_runs(&mut odd), st);
            }
            // What stays with the code point before it, a control excepted, as in the first loop.
            let ascii = |b: u8| b < 0x20 || b == 0x7F;
            let two = |i: usize| (0xC2..0xE0).contains(&buf[i]) && {
                let cp = (buf[i] as usize & 31) << 6 | (buf[i + 1] as usize & 63);
                q.two_ctl[cp >> 3] >> (cp & 7) & 1 == 1
            };
            let ctl = _mm512_cmplt_epu8_mask(v0, _mm512_set1_epi8(0x20)) | _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0x7F));
            let mut after = ctl << 1 | (ascii(buf[p - 1]) || two(p - 2)) as u64 | (two(p - 1) as u64) << 1;
            // The controls of two bytes, one code point at a time: an emoji has few beside it.
            let mut twos = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v0, _mm512_set1_epi8(0xC2u8 as i8)), _mm512_set1_epi8(0x1E)) & stuck >> 2;
            while twos != 0 {
                after |= (two(p + twos.trailing_zeros() as usize) as u64) << twos.trailing_zeros() << 2;
                twos &= twos - 1;
            }
            bounds[c] &= !(stuck & !after) & !gone;
            taken |= 1 << i;
        }
        taken
    }
}

/// For the chunks `from..to`: `bounds[c]` gets the code point starts of
/// chunk `c`, less an LF after a CR and less the marks that have no ASCII
/// control before them; bit `c` of `plain` is set where every code point
/// that starts in chunk `c` is calm and one of them is plain, or where the
/// chunk has emoji in it and the third loop took it: what joins in an emoji
/// is then out of `bounds[c]` too. Where the bit and the bit before it are
/// set, `bounds[c]` is the answer: a scan that the chunk before could hand
/// on was ended there by the plain one, or read back in the text by the
/// third loop. `from` is a multiple of 64: the words of `plain` it touches
/// are its own.
///
/// `buf` = 4 bytes of padding, the text, 128 bytes of padding.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
pub unsafe fn scout(q: &Plain, buf: &[u8], len: usize, from: usize, to: usize, bounds: &mut [u64], plain: &mut [u64]) {
    debug_assert!(from % 64 == 0);
    for at in (from..to).step_by(64) { unsafe { word(q, buf, len, at, (at + 64).min(to), bounds, plain) }; }
}

/// The scout of one word of chunks, `from..to`. Its third loop is called when
/// the other two are done with the word: a call among them is paid by every
/// chunk, in what the allocator does around it.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn word(q: &Plain, buf: &[u8], len: usize, from: usize, to: usize, bounds: &mut [u64], plain: &mut [u64]) {
    unsafe {
        // The slices as pointers: a length kept for a check that never fails is a register
        // the loops below do not have, and the allocator takes it from the path of ASCII.
        debug_assert!(bounds.len() >= to && plain.len() >= to.div_ceil(64) && buf.len() >= 64 * to + 6 && to - from <= 64);
        // What the first loop found out about a chunk it leaves to the third: the leads the
        // tables know neither as plain nor as marks, and the marks.
        let mut told = [const { core::mem::MaybeUninit::<[u64; 2]>::uninit() }; 64];
        let told = told.as_mut_ptr() as *mut [u64; 2];
        let text = buf;
        let (buf, mut bounds, mut plain) = (Raw(buf.as_ptr() as *mut u8), Raw(bounds.as_mut_ptr()), Raw(plain.as_mut_ptr()));
        let ld = |p: usize| _mm512_loadu_si512(buf.as_ptr().add(p) as *const _);
        let tab = |a: &[u8], i: usize| _mm512_loadu_si512(a.as_ptr().add(64 * i) as *const _);
        let offs = _mm512_set1_epi64(0x3830_2820_1810_0800);
        let (cr, lf) = (_mm512_set1_epi8(b'\r' as i8), _mm512_set1_epi8(b'\n' as i8));
        // Bit `lo & 7` of each lane's byte.
        let bit = |m: u64, bytes: __m512i, lo: __m512i| _mm512_mask_bitshuffle_epi64_mask(m, bytes, _mm512_ternarylogic_epi32(lo, _mm512_set1_epi8(7), offs, 0xEA));
        let lead = _mm512_set1_epi64(q.lead as i64);
        let (in_lead, in_second, in_last) = (tab(&q.in_lead, 0), tab(&q.in_second, 0), tab(&q.in_last, 0));
        let mut cr_in = (buf[3 + 64 * from] == b'\r') as u64;
        // Whether a conjunct is open into a chunk, at its first code point, is the one
        // state a chunk hands the next, and only a chunk with a linker in it does: a bit
        // a chunk in a word, and here the bit handed to the word that comes.
        // What the second loop of a word hands the second loop of the next waits in memory,
        // read and written as volatile: the first loop has no register to carry it in, and
        // the allocator would take one from it all the same.
        debug_assert!(from % 64 == 0);
        let mut kept = [(from > 0 && open_before(q, text, 4 + 64 * from)) as u64, 0, 0];
        let kept = kept.as_mut_ptr();
        // The row of the script the last such chunk was in, and its key in every byte: a
        // key no chunk has, to begin with.
        let (mut row_lo, mut row_hi, mut held) = (_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_set1_epi8(-1));
        let e0c = _mm512_set1_epi8(0xE0u8 as i8);
        // The chunks the branch on three-byte leads remembers: this one and two before.
        const RECENT: u64 = 0x07;
        let mut three = 0u64;
        for w in from / 64..to.div_ceil(64) {
            let base = 64 * w;
            let n = (base + 64).min(to) - base;
            // Two loops over a word of chunks, and each has the registers to itself: a
            // chunk whose every lead is E0 waits for the second. The bits of a word are
            // kept in a register: a bit or-ed into memory a chunk makes every chunk wait
            // for the store of the one before.
            // Which chunks wait is kept in memory, where the word will be: the first loop
            // has no register for it, and only a chunk that waits pays for the store.
            // The bits of the chunks come in at the top of `acc`, and the one bit it starts
            // with counts them: when it falls out at the bottom the word is done.
            let mut acc = 1u64 << (n - 1);
            plain[w] = 0;
            let mut c = base;
            'first: loop {
                let mut v0 = ld(4 + 64 * c);
                let (mut hi, mut crm) = (_mm512_movepi8_mask(v0), _mm512_cmpeq_epi8_mask(v0, cr));
                // ASCII with no CR in it or before it: a boundary at every byte. A run of
                // such chunks is a loop of its own, or it would carry what the other chunks
                // keep alive; and the other chunks do not pass through it.
                while (hi | crm | cr_in) == 0 {
                    bounds[c] = !0;
                    let last = acc & 1 != 0;
                    acc = acc >> 1 | 1 << 63;
                    c += 1;
                    if last { break 'first; }
                    v0 = ld(4 + 64 * c);
                    (hi, crm) = (_mm512_movepi8_mask(v0), _mm512_cmpeq_epi8_mask(v0, cr));
                }
                let ok = 'chunk: {
                let k0 = _mm512_cmplt_epi8_mask(v0, _mm512_set1_epi8(-64));
                let mut starts = !k0;
                let after_cr = (crm << 1) | cr_in;
                cr_in = crm >> 63;
                if after_cr != 0 { starts &= !(after_cr & _mm512_cmpeq_epi8_mask(v0, lf)); }
                bounds[c] = starts;
                // The lead bytes of the chunk, less those that settle it themselves.
                let all = hi & !k0;
                let leads = all & !_mm512_mask_bitshuffle_epi64_mask(all, lead, v0);
                let mut ok = true;
                // Whether a chunk has a lead of three bytes to look up is what a text does
                // not tell in advance: in Chinese two chunks of three have one, a mark of
                // punctuation among the ideographs, and a branch on it is wrong every third
                // time, at fifty cycles a time, the chunks begun behind it thrown away. So
                // the branch is on this chunk and the two before it, a bit a chunk: the
                // same for chunks on end, and a lookup with no lead to ask of finds none.
                // A chunk with no lead to look up, after three with no such lead of three
                // bytes, is done here, and what is remembered stays as it was: nothing.
                // A script where such a lead is rare pays a lookup or two after each.
                if leads | three != 0 {
                    // Every lead E0: a chunk that may be of one script.
                    let e0 = _mm512_cmpeq_epi8_mask(v0, e0c);
                    if (leads != 0) & (all & !e0 == 0) { plain[w] |= 1 << (c % 64); break 'chunk false; }
                    // What follows a lead is read past it.
                    let (p, v1) = (4 + 64 * c, ld(5 + 64 * c));
                    let three_up = _mm512_cmpge_epu8_mask(v0, e0c);
                    let four = _mm512_cmpge_epu8_mask(v0, _mm512_set1_epi8(0xF0u8 as i8));
                let (l2, l3, l4) = (leads & !three_up, leads & three_up & !four, leads & four);
                let mut good = 0;
                // A table of 2048 code points: code point >> 3 is five bits of one byte and
                // three of the next.
                let exact = |hi: __m512i, lo: __m512i, a: &[u8], m: u64| {
                    let idx = _mm512_or_si512(
                        _mm512_and_si512(_mm512_slli_epi16(hi, 3), _mm512_set1_epi8(0xF8u8 as i8)),
                        _mm512_and_si512(_mm512_srli_epi16(lo, 3), _mm512_set1_epi8(0x07)));
                    bit(m, _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(tab(a, 0), idx, tab(a, 1)), _mm512_movepi8_mask(idx), _mm512_permutex2var_epi8(tab(a, 2), idx, tab(a, 3))), lo)
                };
                if l2 != 0 { good |= exact(v0, v1, &q.two, l2); }
                // Three and four: a block is four bits of one byte and six of the next.
                let block = |hi: __m512i, lo: __m512i, a: &[u8], m: u64| {
                    let idx = _mm512_or_si512(
                        _mm512_and_si512(_mm512_slli_epi16(hi, 3), _mm512_set1_epi8(0x78)),
                        _mm512_and_si512(_mm512_srli_epi16(lo, 3), _mm512_set1_epi8(0x07)));
                    bit(m, _mm512_permutex2var_epi8(tab(a, 0), idx, tab(a, 1)), lo)
                };
                // E0 has no plain block: its code points go to the marks below.
                let l3 = l3 & !e0;
                three = three << 1 & RECENT | (l3 != 0) as u64;
                if three != 0 {
                    good |= block(v0, v1, &q.bmp, l3);
                    let v2 = ld(p + 2);
                    let any = _mm512_ternarylogic_epi32(_mm512_permutexvar_epi8(v0, in_lead), _mm512_permutexvar_epi8(v1, in_second), _mm512_permutexvar_epi8(v2, in_last), 0x80);
                    good |= _mm512_mask_test_epi8_mask(l3, any, any);
                }
                if l4 != 0 {
                    // Four under F0: plane 1 by its blocks, a second byte of 90..9F and the
                    // next two bytes for the block; planes 2 and 3, from A0 up, whole.
                    let f0 = l4 & _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0xF0u8 as i8));
                    let ideographs = _mm512_cmpge_epu8_mask(v1, _mm512_set1_epi8(0xA0u8 as i8));
                    good |= block(v1, ld(p + 2), &q.sup, f0 & !ideographs);
                    if q.han { good |= f0 & ideographs; }
                }
                ok = good == leads;
                if !ok {
                    // What is not plain may be a mark, or under E0, where the scripts with
                    // marks in every word are and every code point has its bits.
                    let (v2, left) = (ld(p + 2), leads & !good);
                    let mut join = 0;
                    if left & !three_up != 0 { join |= exact(v0, v1, &q.two_marks, left & !three_up); }
                    let e0 = left & e0;
                    if e0 != 0 {
                        let plain = exact(v1, v2, &q.e0, e0);
                        good |= plain;
                        join |= exact(v1, v2, &q.e0_marks, e0 & !plain);
                    }
                    let mixed = left & l3 & !e0;
                    if mixed != 0 {
                        let both = _mm512_and_si512(_mm512_permutexvar_epi8(v0, in_lead), _mm512_permutexvar_epi8(v1, in_second));
                        join |= _mm512_mask_test_epi8_mask(mixed, both, _mm512_permutexvar_epi8(v2, tab(&q.in_last_marks, 0)));
                    }
                    // Marks alone would hand on whatever scan the chunk was handed.
                    ok = good | join == leads && starts & !join != 0;
                    if ok {
                        // A mark stays with what is before it, a control excepted: the plain
                        // controls are of one byte and of two. The byte before the text is one.
                        let ascii = |b: u8| b < 0x20 || b == 0x7F;
                        let two = |i: usize| (0xC2..0xE0).contains(&buf[i]) && {
                            let cp = (buf[i] as usize & 31) << 6 | (buf[i + 1] as usize & 63);
                            q.two_ctl[cp >> 3] >> (cp & 7) & 1 == 1
                        };
                        let ctl = _mm512_cmplt_epu8_mask(v0, _mm512_set1_epi8(0x20)) | _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0x7F));
                        let ctl2 = if all & !three_up != 0 { exact(v0, v1, &q.two_ctl, all & !three_up) } else { 0 };
                        let after = ctl << 1 | ctl2 << 2 | (ascii(buf[p - 1]) || two(p - 2)) as u64 | (two(p - 1) as u64) << 1;
                        bounds[c] = starts & !(join & !after);
                    } else if good | join != leads {
                        // What is neither may be what an emoji is spelled with: the third loop,
                        // which is told what is known already.
                        kept.add(2).write_volatile(kept.add(2).read_volatile() | 1 << (c % 64));
                        told.add(c - from).write([leads & !(good | join), join]);
                    }
                }
                }
                ok
                };
                let last = acc & 1 != 0;
                acc = acc >> 1 | (ok as u64) << 63;
                c += 1;
                if last { break; }
            }
            let acc = acc >> (64 - n);
            // The second: chunks of one script under E0, and ASCII. Its 128 code points are
            // a row, and a byte of the row holds every bit the rules ask of such a text.
            // `opened` are the chunks a conjunct is open into. A chunk of more scripts, or
            // of marks alone, is left to the three passes.
            let (mut todo, mut done, mut opened) = (plain[w], 0u64, kept.read_volatile());
            // Of the row held: whether every code point of it is one the chunk may have, and
            // whether a linker is among them. Most rows spare a chunk both questions.
            let (mut open_in, mut row) = (0u64, kept.add(1).read_volatile());
            while todo != 0 {
                let i = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                let (c, p) = (base + i, 4 + 64 * (base + i));
                let (v0, v1, v2) = (ld(p), ld(p + 1), ld(p + 2));
                let k0 = _mm512_cmplt_epi8_mask(v0, _mm512_set1_epi8(-64));
                let (all, starts) = (_mm512_movepi8_mask(v0) & !k0, bounds[c]);
                let mids = _mm512_and_si512(v1, _mm512_set1_epi8(0x1E));
                if _mm512_mask_cmpneq_epi8_mask(all, mids, held) != 0 {
                    // Another script than the last chunk's, or more than one.
                    let mid = buf[p + 1 + all.trailing_zeros() as usize] & 0x1E;
                    let key = _mm512_set1_epi8(mid as i8);
                    if _mm512_mask_cmpneq_epi8_mask(all, mids, key) != 0 { continue; }
                    held = key;
                    let at = q.e0_props.as_ptr().add(64 * mid as usize) as *const __m512i;
                    (row_lo, row_hi) = (_mm512_loadu_si512(at), _mm512_loadu_si512(at.add(1)));
                    let any = |b: u8| _mm512_test_epi8_mask(row_lo, _mm512_set1_epi8(b as i8)) | _mm512_test_epi8_mask(row_hi, _mm512_set1_epi8(b as i8)) != 0;
                    let known = _mm512_test_epi8_mask(row_lo, _mm512_set1_epi8((PLAIN | MARK | LINK) as i8)) & _mm512_test_epi8_mask(row_hi, _mm512_set1_epi8((PLAIN | MARK | LINK) as i8)) == !0;
                    row = known as u64 | (any(LINK) as u64) << 1;
                }
                let idx = _mm512_ternarylogic_epi32(v2, _mm512_slli_epi16(v1, 6), _mm512_set1_epi8(0x40), 0xF8);
                let props = _mm512_permutex2var_epi8(row_lo, idx, row_hi);
                let has = |b: u8| _mm512_mask_test_epi8_mask(all, props, _mm512_set1_epi8(b as i8));
                if row & 1 == 0 && has(PLAIN | MARK | LINK) != all { continue; }
                let join = has(MARK | LINK);
                // Marks alone would hand on whatever the chunk was handed.
                if starts & !join == 0 { continue; }
                let mut gone = 0;
                let open = opened >> i & 1 != 0;
                // In a row with linkers every chunk asks: whether this one has any is a branch
                // that goes either way.
                if row & 2 != 0 || open {
                    let link = has(LINK);
                    // GB9c on bytes: from a linker through the bytes of the linkers and
                    // marks that keep a conjunct open, onto a consonant. What is not ASCII
                    // here is of three bytes, the bytes of a code point seven times its
                    // lead; a linker is one of the run, and one carry from its lead goes
                    // through it all.
                    // Both sums, with a conjunct open into the chunk and without: what a chunk
                    // hands the next then waits for what it was handed in one `and`, not in a sum.
                    let run = has(CHAIN).wrapping_mul(7);
                    let (to, through) = link.overflowing_add(run);
                    let (to_open, through_open) = (link | !k0 & (!k0).wrapping_neg()).overflowing_add(run);
                    gone = (if open { to_open } else { to }) & !run & has(CONS);
                    // Open into the next chunk: its bit, or past the word the bit handed on.
                    let out = (through as u64 | opened >> i & through_open as u64) << i;
                    opened |= out << 1;
                    open_in |= out >> 63;
                }
                // The byte before the text is a control. One of two bytes is not in such a
                // chunk: it may end before the chunk or in it, and seldom is there one.
                let (before, far) = (buf[p - 1], buf[p - 2]);
                let ctl = _mm512_cmplt_epu8_mask(v0, _mm512_set1_epi8(0x20)) | _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0x7F));
                let mut after = ctl << 1 | (before < 0x20 || before == 0x7F) as u64;
                if before & 0xE0 == 0xC0 || far & 0xE0 == 0xC0 {
                    let ctl2 = |i: usize| (0xC2..0xE0).contains(&buf[i]) && {
                        let cp = (buf[i] as usize & 31) << 6 | (buf[i + 1] as usize & 63);
                        q.two_ctl[cp >> 3] >> (cp & 7) & 1 == 1
                    };
                    after |= ctl2(p - 2) as u64 | (ctl2(p - 1) as u64) << 1;
                }
                bounds[c] = starts & !(join & !after) & !gone;
                done |= 1 << i;
            }
            kept.write_volatile(open_in);
            kept.add(1).write_volatile(row);
            // A conjunct open into a chunk that did not look for it.
            plain[w] = (acc | done) & !(opened & !done);
            kept.add(2).write_volatile(kept.add(2).read_volatile() & !opened);
        }
        // Past the end of the text the padding looks like code point starts.
        if to == len.div_ceil(64) && len % 64 != 0 { bounds[to - 1] &= (1u64 << (len % 64)) - 1; }
        // The third loop. With no chunk waiting, a joiner that ends the word before may
        // still have its pictograph in this one.
        let emo = kept.add(2).read_volatile();
        if emo != 0 || from > 0 && (buf[1 + 64 * from] == 0xE2 || buf[2 + 64 * from] == 0xE2 || buf[3 + 64 * from] == 0xE2) {
            plain[from / 64] |= emoji(q, text, from, to, emo, bounds.0, told);
        }
    }
}
