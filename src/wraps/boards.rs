//! Where a line may wrap, 64 bytes at a step, for a machine with AVX2 and no AVX-512: over the byte lanes
//! of hakmem.
//!
//! The kinds of a chunk are told as the words tell their classes: ASCII by a table, the leads that say
//! it all alone, two leads and four rows kept from the chunks before. A kind has a number of six bits
//! (`gates::CODE`), and the chunk is then eight words of 64 bits, boards as a chess engine has them: six
//! of the number, one of the bytes that start no code point, one of the kinds this does not take. The
//! rules are gates over the boards (`gates`), made from the tables; what they remember from the left is
//! eight more boards, the bits of a state that a link asks, and a run of spaces or of a number carries a
//! bit along as a rook's ray does.
//!
//! No state is carried: a break is told by the kind, the kind before and those bits of the state before
//! that. A mark is to this a byte more of the code point it holds on to. A chunk with a kind seldom met
//! goes by the table a code point at a time, which starts from what the kind and the bits before it make.
use super::gates;
use super::{CAP, HARD, LINK, MARK, T, YET, ask_after, kind_at};
use hakmem::Lanes;
use hakmem::isa::{Isa, Kernel, Level};

const NO: u8 = 63;

/// The shortest text this is worth its setting up for.
pub(super) const WORTH: usize = 192;

/// The level of the machine, where this is the shortest way it has: below AVX2 a table of 64 kinds is four
/// lookups of sixteen, and the table that walks a code point at a time is as fast.
pub(super) fn level() -> Option<Level> {
    match hakmem::isa::detect() {
        #[cfg(target_arch = "x86_64")]
        level @ (Level::X86V3(_) | Level::X86V4(_)) => Some(level),
        level @ Level::Native(_) if cfg!(target_feature = "avx2") => Some(level),
        _ => None,
    }
}

/// A bit at every byte a line may break before. `bits` is of zeros. Returns the number of pieces.
pub(super) fn fill(level: Level, s: &[u8], bits: &mut [u64]) -> usize {
    // A closure this long is left a call, with none of the features of the level: a kernel as a type.
    struct Breaks<'a>(&'a [u8], &'a mut [u64]);
    impl Kernel for Breaks<'_> {
        type Output = usize;
        #[inline(always)]
        fn run<I: Isa>(self, cpu: I) -> usize { breaks(cpu, self.0, self.1) }
    }
    level.call(Breaks(s, bits))
}

/// A row kept: the lead its code points have and, of three bytes, the byte after it; and its 64 kinds.
#[derive(Clone, Copy)]
struct Row<V> { lead: V, next: V, two: V, kinds: V, is: (u8, u8) }

/// What the classifier keeps from chunk to chunk, and the tables it holds in registers.
struct Kept<V> { low: V, high: V, codes: V, more: V, zwj: u8, whole: [u8; 16], rows: [Row<V>; 4], leads: [(u8, V); 2], code: [u8; 64] }

impl<V: Lanes> Kept<V> {
    fn new(cpu: V::Isa) -> Self {
        let at = |c: u8| V::splat(cpu, c);
        // A kind's number on six boards, and on the last that it says too little for the kernel.
        let code: [u8; 64] = core::array::from_fn(|k| if k >= 62 { 0 } else {
            // A mark has the number of the kind it is where it holds on to nothing, and a bit that says it is one.
            if T.flags[k] & MARK != 0 { return gates::CODE[T.alone[k] as usize] | 0x40; }
            gates::CODE[if k == T.h3 as usize { T.h2 as usize } else { k }] | if T.kflags[k] & (8 | 128) != 0 { 0x80 } else { 0 }
        });
        // What is asked only where a chunk has a mark: a kind no mark holds on to, and the joiner.
        let more: [u8; 64] = core::array::from_fn(|k| if k >= 62 { 0 } else { (if T.flags[k] & HARD != 0 { 0x80 } else { 0 }) | (if k == T.zwj as usize { 0x40 } else { 0 }) });
        Kept { low: V::load(cpu, &T.ascii[..64]), high: V::load(cpu, &T.ascii[64..]), codes: V::load(cpu, &code), more: V::load(cpu, &more), zwj: T.zwj, whole: *T.whole,
            rows: [Row { lead: at(0xFF), next: at(0), two: at(0), kinds: at(0), is: (0xFF, 0) }; 4], leads: [(0xFF, at(YET)); 2], code }
    }
}

/// Where a chunk has the lead of a row kept, and of three bytes the byte after it.
#[inline(always)]
fn row_hit<V: Lanes>(r: &Row<V>, v: V, v1: V) -> V { v.cmp_eq(r.lead).and(v1.cmp_eq(r.next).or(r.two)) }

/// The boards of a chunk: six of the kind's number, where a byte starts no code point, where a kind says too
/// little. The kinds are told 64 bytes at once, as the words tell their classes.
#[inline(always)]
fn boards<V: Lanes<Bitmask = u64>>(cpu: V::Isa, s: &[u8], base: usize, k: &mut Kept<V>) -> ([u64; 11], V) {
    let (v, v1, v2) = (V::load(cpu, &s[base..base + 64]), V::load(cpu, &s[base + 1..base + 65]), V::load(cpu, &s[base + 2..base + 66]));
    let high = v.cmp_ge(V::splat(cpu, 0x80));
    let lead = v.cmp_ge(V::splat(cpu, 0xC0));
    let mut kinds = k.low.permute(v).blend(k.high.permute(v), v.cmp_ge(V::splat(cpu, 64)));
    let mut left = 0u64;
    if high.to_bitmask() != 0 {
        let yet = V::splat(cpu, YET);
        kinds = kinds.blend(V::splat(cpu, NO), high).blend(yet, lead);
        kinds = kinds.blend(v.and(V::splat(cpu, 15)).lut16(k.whole), lead.and(v.cmp_lt(V::splat(cpu, 0xF0))).and(v.cmp_ge(V::splat(cpu, 0xE0))));
        left = kinds.cmp_eq(yet).to_bitmask();
        if left != 0 && k.leads[0].0 != 0xFF {
            for &(x, under) in &k.leads { kinds = kinds.blend(under.permute(v1), v.cmp_eq(V::splat(cpu, x))); }
            left = kinds.cmp_eq(yet).to_bitmask();
        }
        if left != 0 {
            for r in &k.rows { kinds = kinds.blend(r.kinds.permute(v2.blend(v1, r.two)), row_hit(r, v, v1)); }
            left = kinds.cmp_eq(yet).to_bitmask();
        }
    }
    let codes = k.codes.permute(kinds.and(V::splat(cpu, 63)));
    // Six boards of the number; a byte that starts no code point; a kind that says too little; a mark; and,
    // asked below, the joiner and a kind no mark holds on to.
    let mut w: [u64; 11] = [codes.shl(7).to_bitmask(), codes.shl(6).to_bitmask(), codes.shl(5).to_bitmask(), codes.shl(4).to_bitmask(), codes.shl(3).to_bitmask(), codes.shl(2).to_bitmask(),
        high.to_bitmask() & !lead.to_bitmask(), codes.to_bitmask(), codes.shl(1).to_bitmask(), 0, 0];
    if left != 0 {
        let (mut hits, mut lead_hits) = ([0u32; 4], [0u32; 2]);
        for (r, n) in k.rows.iter().zip(&mut hits) { *n = row_hit(r, v, v1).to_bitmask().count_ones(); }
        for (&(x, _), n) in k.leads.iter().zip(&mut lead_hits) { *n = v.cmp_eq(V::splat(cpu, x)).to_bitmask().count_ones(); }
        let (mut new, mut new_lead) = (0, false);
        while left != 0 {
            let p = base + left.trailing_zeros() as usize;
            let bit = left & left.wrapping_neg();
            left ^= bit;
            let c = k.code[kind_at(s, p).0 as usize];
            for j in 0..6 { if c >> j & 1 != 0 { w[j] |= bit; } }
            if c & 0x80 != 0 { w[7] |= bit; }
            if c & 0x40 != 0 { w[8] |= bit; }
            let kind = kind_at(s, p).0;
            if kind == k.zwj { w[9] |= bit; }
            if T.flags[kind as usize] & HARD != 0 { w[10] |= bit; }
            let (x, y) = (s[p], s[p + 1]);
            if x & 0xF0 == 0xE0 && T.under[(x as usize & 15) * 64 + (y as usize & 63)] != YET {
                if !new_lead && k.leads.iter().all(|l| l.0 != x) {
                    k.leads[(lead_hits[1] < lead_hits[0]) as usize] = (x, V::load(cpu, &T.under[(x as usize & 15) * 64..][..64]));
                    new_lead = true;
                }
                continue;
            }
            if new == 2 || x >= 0xF0 { continue; }
            let (block, next, two) = if x < 0xE0 { (x as usize & 0x1F, 0, 0xFF) } else { ((x as usize & 0x0F) << 6 | y as usize & 0x3F, y, 0) };
            if k.rows[0].is == (x, next) || k.rows[1].is == (x, next) || k.rows[2].is == (x, next) || k.rows[3].is == (x, next) { continue; }
            let row = T.index[2 * block] as usize | (T.index[2 * block + 1] as usize) << 8;
            let i = (0..4).min_by_key(|&i| hits[i]).unwrap();
            hits[i] = u32::MAX;
            k.rows[i] = Row { lead: V::splat(cpu, x), next: V::splat(cpu, next), two: V::splat(cpu, two), kinds: V::load(cpu, &T.rows[64 * row..][..64]), is: (x, next) };
            new += 1;
        }
    }
    if w[8] != 0 {
        let more = k.more.permute(kinds.and(V::splat(cpu, 63)));
        w[9] |= more.shl(1).to_bitmask();
        w[10] |= more.to_bitmask();
    }
    (w, kinds)
}

/// A bit run up through a run of `through`, from the bit under the run: the ray of a rook.
#[inline(always)]
fn ray(from: u64, through: u64) -> u64 { (from.wrapping_add(through) ^ through) & through }

#[inline(always)]
fn breaks<I: Isa>(cpu: I, s: &[u8], bits: &mut [u64]) -> usize where I::U8x64: Lanes<Bitmask = u64, Isa = I> {
    let mut kept = Kept::<I::U8x64>::new(cpu);
    let n = s.len();
    let bits_of = |x: u8| -> [u64; 8] { core::array::from_fn(|j| (x >> j & 1) as u64) };
    let after = |k: usize, class: u8| -> usize { if T.kflags[k] & LINK != 0 { T.new[((class & T.field[k]).min(CAP) | T.offset[k]) as usize] as usize } else { T.reset[k] as usize } };
    let back = |mut q: usize| { while s[q] & 0xC0 == 0x80 { q -= 1; } q };
    let (is_mark, is_hard) = (|k: usize| T.flags[k] & MARK != 0, |k: usize| T.flags[k] & HARD != 0);
    // Where the code point at `q` and the marks that hold on to it start, and the kind they are together: a
    // mark with nothing to hold on to is of a kind of its own.
    let cluster = |mut q: usize| -> (usize, usize) {
        loop {
            let k = kind_at(s, q).0 as usize;
            if !is_mark(k) { return (q, k); }
            if q == 0 { return (q, T.alone[k] as usize); }
            let q1 = back(q - 1);
            if is_hard(kind_at(s, q1).0 as usize) { return (q, T.alone[k] as usize); }
            q = q1;
        }
    };
    // Whether the last byte of the chunk before is of a joiner; and whether the table is not to say the break
    // of its first code point, which the kernel has said.
    let (mut zc, mut said) = (0u64, false);
    // From the table: the state, the one before the last code point, and the last kind. From the kernel: the
    // boards' last bits, and the classes of the last chunk whole, for the table to start from.
    let mut state = Some((T.start as usize, T.start as usize, usize::MAX));
    let (mut kc, mut vc, mut cc) = ([0u64; 6], [0u64; 8], [0u64; 8]);
    let mut last_c = [0u64; 8];
    let (mut p, mut base, mut total) = (0, 0, 0usize);
    while base < n {
        let mut done = false;
        if base + 66 <= n && p < base + 64 {
            let (w, _) = boards(cpu, s, base, &mut kept);
            let mut cont = w[6];
            let j0 = p.saturating_sub(base);
            // A mark holds on to the code point before it, as a byte after the first does to its first: but
            // for one that comes after a space, the start of a line or of the text.
            let (mut held, mut forbid, mut zw_out) = (0u64, 0u64, 0u64);
            if w[8] != 0 || zc != 0 {
                let f = (!cont).trailing_zeros() as usize;
                let lone = f < 64 && (base + f == 0 || is_hard(kind_at(s, back(base + f - 1)).0 as usize));
                let hard = w[10] | ray(w[10] << 1 & cont, cont);
                held = w[8] & !(hard << 1 | if lone { 1 << f } else { 0 });
                // No line breaks after a joiner, whatever it holds on to.
                let zw = w[9] | ray((w[9] << 1 | zc) & cont, cont);
                forbid = zw << 1 | zc;
                zw_out = zw >> 63;
                if state.is_some() { forbid &= !(1 << j0); }
                cont |= held;
            }
            // A kind that says too little is on its board: the chunk is the table's, before any gate. And the
            // table that takes over after a chunk starts at a code point of it that holds on to nothing.
            if w[7] >> j0 != 0 || !cont & !1 == 0 {} else {
                let low = (1u64 << j0) - 1;
                let (mut kc_in, mut vc_in, mut cc_in) = (kc, vc, cc);
                if let Some((st, sb, last)) = state {
                    kc_in = if last == usize::MAX { [0; 6] } else { let c = gates::CODE[if last == T.h3 as usize { T.h2 as usize } else { last }]; core::array::from_fn(|j| (c >> j & 1) as u64) };
                    (vc_in, cc_in) = (bits_of(T.class[st]), bits_of(T.class[sb]));
                }
                let mut k: [u64; 6] = core::array::from_fn(|j| w[j] & !held);
                // The bytes of a code point after its first take its kind.
                if cont != 0 { for j in 0..6 { k[j] |= ray((k[j] << 1 | kc_in[j]) & cont, cont); } }
                let pk: [u64; 6] = core::array::from_fn(|j| k[j] << 1 | kc_in[j]);
                let f = gates::first(&k, &pk);
                if f.bail & !low != 0 {} else {
                    // What is before the first code point of this chunk that the kernel takes is the table's.
                    let (digit, within, space) = (f.digit & !low, f.within & !low, f.space & !low);
                    let mut v = f.l;
                    v[0] ^= ray((digit << 1 | vc_in[0] << j0) & within, within);
                    for j in 5..8 {
                        // Below the first code point the kernel takes, the gates read kinds they were not made for.
                        let own = f.l[j] & !space & !low;
                        v[j] = own | ray((own << 1 | vc_in[j] << j0) & space, space);
                    }
                    for j in 0..8 { v[j] = v[j] & !low | low & 0u64.wrapping_sub(vc_in[j]); }
                    // The classes before a code point, at every byte of it.
                    let mut c: [u64; 8] = core::array::from_fn(|j| v[j] << 1 | vc_in[j]);
                    if cont != 0 { for j in 0..8 { c[j] &= !cont; c[j] |= ray((c[j] << 1 | cc_in[j]) & cont, cont); } }
                    let pc: [u64; 8] = core::array::from_fn(|j| c[j] << 1 | cc_in[j]);
                    let (mut brk, mut ask) = gates::second(&f, &k, &pk, &pc);
                    let starts = !cont & !low;
                    brk &= starts;
                    ask &= starts;
                    if let Some((st, _, _)) = state {
                        let (kk, len) = kind_at(s, p);
                        let e = T.trans(st, kk as usize);
                        let yes = if e & 0x200 != 0 { ask_after(s, p + len, e >> 10, kk as usize) } else { e >> 8 & 1 != 0 };
                        brk = brk & !(1 << j0) | (yes as u64) << j0;
                        ask &= !(1 << j0);
                    }
                    while ask != 0 {
                        let j = ask.trailing_zeros() as usize;
                        ask &= ask - 1;
                        let q = back(base + j - 1);
                        let class = (0..8).fold(0u8, |a, x| a | ((pc[x] >> j & 1) as u8) << x);
                        let (kk, len) = kind_at(s, base + j);
                        let e = T.trans(after(cluster(q).1, class), kk as usize);
                        if ask_after(s, base + j + len, e >> 10, kk as usize) { brk |= 1 << j } else { brk &= !(1 << j) }
                    }
                    let added = brk & !forbid;
                    bits[base >> 6] |= added;
                    total += added.count_ones() as usize;
                    zc = zw_out;
                    kc = core::array::from_fn(|j| k[j] >> 63);
                    vc = core::array::from_fn(|j| v[j] >> 63);
                    cc = core::array::from_fn(|j| c[j] >> 63);
                    last_c = c;
                    state = None;
                    p = base + 64;
                    done = true;
                }
            }
        }
        if !done && p < base + 64 {
            // By the table. After the kernel it starts at the last code point the kernel took, with the state
            // that the kind before it and the classes before that make.
            let (mut st, mut sb, mut last) = state.unwrap_or_else(|| {
                let q = cluster(back(base - 1)).0;
                p = q;
                said = true;
                if q == 0 { return (T.start as usize, T.start as usize, usize::MAX); }
                let class = (0..8).fold(0u8, |a, x| a | ((last_c[x] >> (q - 1 + 64 - base) & 1) as u8) << x);
                let st = after(cluster(back(q - 1)).1, class);
                (st, st, usize::MAX)
            });
            while p < (base + 64).min(n) {
                let (k, len) = kind_at(s, p);
                let e = T.trans(st, k as usize);
                let mut yes = e >> 8 & 1;
                if e & 0x200 != 0 { yes = ask_after(s, p + len, e >> 10, k as usize) as usize; }
                if !said { bits[p >> 6] |= (yes as u64) << (p & 63); total += yes; }
                said = false;
                // A mark that holds on leaves the kind and the state before as they were.
                let k = k as usize;
                if is_mark(k) && last != usize::MAX && !is_hard(last) { st = e & 0xFF; } else { (sb, st, last) = (st, e & 0xFF, if is_mark(k) { T.alone[k] as usize } else { k }); }
                p += len;
            }
            state = Some((st, sb, last));
            zc = 0;
        }
        base += 64;
    }
    if let Some(first) = bits.first_mut() && *first & 1 == 0 { *first |= 1; total += 1; }
    total
}

