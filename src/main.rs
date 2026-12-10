//! UAX #29 grapheme breaks as an explicit Mealy machine over property triples
//! (GCB, ExtPict, InCB), minimised, checked against GraphemeBreakTest.txt,
//! printed in the monoid analyser's format.
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use zwj::ucd::*;

fn main() {
    if std::env::args().nth(1).as_deref() == Some("blocks") { return blocks(); }
    if std::env::args().nth(1).as_deref() == Some("windows") { return windows(); }
    if std::env::args().nth(1).as_deref() == Some("cache") { return cache(); }
    if std::env::args().nth(1).as_deref() == Some("formula") { return formula_check(); }
    if std::env::args().nth(1).as_deref() == Some("tables") { return tables(); }
    if std::env::args().nth(1).as_deref() == Some("indic") { return indic(); }
    let p = props();
    let syms: Vec<Sym> = p.iter().copied().collect::<BTreeSet<_>>().into_iter().collect();
    let mut counts: BTreeMap<Sym, usize> = BTreeMap::new();
    for s in &p { *counts.entry(*s).or_default() += 1; }
    eprintln!("{} symbol classes:", syms.len());
    for (s, n) in &counts { eprintln!("  {:20} pict={} incb={:9} {n}", s.gcb, s.pict as u8, s.incb); }

    // Reachable states.
    let start = St { last: "sot", ri_odd: false, emo: 0, incb: 0 };
    let mut idx: HashMap<St, usize> = HashMap::from([(start, 0)]);
    let mut states = vec![start];
    let mut q = VecDeque::from([start]);
    while let Some(s) = q.pop_front() {
        for &x in &syms { let t = step(s, x); if !idx.contains_key(&t) { idx.insert(t, states.len()); states.push(t); q.push_back(t); } }
    }
    eprintln!("{} reachable states", states.len());

    // Moore refinement on Mealy outputs.
    let mut class: Vec<usize> = { let mut m = HashMap::new(); states.iter().map(|&s| { let k: Vec<bool> = syms.iter().map(|&x| brk(s, x)).collect(); let n = m.len(); *m.entry(k).or_insert(n) }).collect() };
    loop {
        let mut m = HashMap::new();
        let new: Vec<usize> = states.iter().enumerate().map(|(i, &s)| { let k = (class[i], syms.iter().map(|&x| class[idx[&step(s, x)]]).collect::<Vec<_>>()); let n = m.len(); *m.entry(k).or_insert(n) }).collect();
        let done = m.len() == class.iter().collect::<BTreeSet<_>>().len();
        class = new; if done { break; }
    }
    let n = class.iter().collect::<BTreeSet<_>>().len();
    eprintln!("{n} states after minimisation");
    let rep: Vec<St> = (0..n).map(|c| states[class.iter().position(|&k| k == c).unwrap()]).collect();
    for (c, s) in rep.iter().enumerate() { eprintln!("  q{c}: {s:?}"); }

    // Conformance against the official tests.
    let (mut ok, mut bad) = (0, 0);
    for line in fs::read_to_string("ucd/GraphemeBreakTest.txt").unwrap().lines() {
        let l = line.split('#').next().unwrap().trim();
        if l.is_empty() { continue; }
        let toks: Vec<&str> = l.split_whitespace().collect();
        let mut s = start; let mut good = true;
        for w in toks[1..].chunks(2) {
            let c = u32::from_str_radix(w[0], 16).unwrap() as usize;
            let want = toks.iter().position(|t| std::ptr::eq(*t, w[0])).map(|i| toks[i - 1] == "÷").unwrap();
            if brk(s, p[c]) != want && s.last != "sot" { good = false; }
            s = step(s, p[c]);
        }
        if good { ok += 1 } else { bad += 1; eprintln!("FAIL {line}") }
    }
    eprintln!("GraphemeBreakTest: {ok} ok, {bad} bad");

    // Machine file: generators = symbols, on minimised states. Merge symbols with equal maps and outputs.
    let mut gens: BTreeMap<(Vec<usize>, Vec<bool>), Vec<String>> = BTreeMap::new();
    for &x in &syms {
        let map: Vec<usize> = rep.iter().map(|&s| class[idx[&step(s, x)]]).collect();
        let out: Vec<bool> = rep.iter().map(|&s| brk(s, x)).collect();
        gens.entry((map, out)).or_default().push(format!("{}{}{}", x.gcb, if x.pict { "+Pict" } else { "" }, if x.incb != "None" { format!("+{}", x.incb) } else { String::new() }));
    }
    println!("UAX29 grapheme breaks, Unicode 18 ({} input classes)", gens.len());
    println!("{n}");
    for ((map, _), names) in &gens {
        println!("# {}", names.join(" "));
        println!("{}: {}", names[0].replace(['+', '_'], ""), map.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" "));
    }
}

/// How homogeneous the class map is over aligned blocks of code points: what a
/// two-level table (block -> class, or block -> row of a mixed block) costs.
/// Block 64 is the one UTF-8 hands over for free: the last byte is the offset.
fn blocks() {
    let p = props();
    let mut eaw = vec![false; 0x110000];
    ranges("ucd/EastAsianWidth.txt", |a, b, q| if q[0] == "W" || q[0] == "F" { for c in a..=b { eaw[c as usize] = true } });
    let ids = |with_width: bool| -> Vec<u16> {
        let mut m: HashMap<(Sym, bool), u16> = HashMap::new();
        (0..0x110000).map(|c| { let k = (p[c], with_width && eaw[c]); let n = m.len() as u16; *m.entry(k).or_insert(n) }).collect()
    };
    let scripts: [(&str, u32, u32); 12] = [
        ("ASCII", 0x0000, 0x007F), ("Latin-1+Ext", 0x0080, 0x024F), ("Combining", 0x0300, 0x036F),
        ("Cyrillic", 0x0400, 0x04FF), ("Arabic", 0x0600, 0x06FF), ("Devanagari", 0x0900, 0x097F),
        ("Bengali..Malay.", 0x0980, 0x0D7F), ("Thai", 0x0E00, 0x0E7F), ("CJK punct+kana", 0x3000, 0x30FF),
        ("CJK unified", 0x4E00, 0x9FFF), ("Hangul syll.", 0xAC00, 0xD7A3), ("Emoji", 0x1F300, 0x1FAFF),
    ];
    for with_width in [false, true] {
        let cls = ids(with_width);
        let nclass = cls.iter().max().unwrap() + 1;
        println!("\n== classes: {} ({})", nclass, if with_width { "GCB x ExtPict x InCB x wide" } else { "GCB x ExtPict x InCB" });
        println!("{:>6} {:>9} {:>7} {:>8} {:>9} {:>10} | mixed share of code points per range", "block", "range", "blocks", "mixed", "distinct", "table B");
        for k in [4u32, 5, 6, 7, 8, 10, 12] {
            let bs = 1usize << k;
            for (name, lim) in [("BMP", 0x10000usize), ("all", 0x110000)] {
                let nb = lim / bs;
                let mut mixed = 0;
                let mut distinct: BTreeSet<&[u16]> = BTreeSet::new();
                let mut is_mixed = vec![false; nb];
                for b in 0..nb {
                    let row = &cls[b * bs..(b + 1) * bs];
                    if row.iter().any(|&c| c != row[0]) { mixed += 1; is_mixed[b] = true; distinct.insert(row); }
                }
                // Level 1: a byte per block (class, or mixed-row id); level 2: a byte per entry of each distinct mixed row.
                let bytes = nb + distinct.len() * bs;
                print!("{:>6} {:>9} {:>7} {:>8} {:>9} {:>10} |", bs, name, nb, mixed, distinct.len(), bytes);
                if name == "all" {
                    for (s, a, z) in scripts {
                        let tot = (z - a + 1) as usize;
                        let m = (a..=z).filter(|&c| is_mixed[c as usize / bs]).count();
                        print!(" {s} {:.0}%", 100.0 * m as f64 / tot as f64);
                    }
                }
                println!();
            }
        }
    }
}

/// Distinct 64-code-point blocks per window of real text: the number of
/// `vpermb` rows a register of code points needs. Mixed = blocks whose class
/// is not one value, the only ones that need a row at all.
fn windows() {
    let p = props();
    let cls: Vec<Sym> = p;
    // Hangul syllables are LV iff (cp - 0xAC00) % 28 == 0: arithmetic, no row.
    let hangul = |b: usize| (0xAC00 / 64..=0xD7A3 / 64).contains(&b);
    let mixed_block: Vec<bool> = (0..0x110000 / 64).map(|b| !hangul(b) && cls[b * 64..b * 64 + 64].iter().any(|s| *s != cls[b * 64])).collect();
    let mut files: Vec<_> = fs::read_dir("corpus").unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    println!("{:>10} {:>8} {:>6} | distinct blocks / 64 cp: mean p50 p90 p99 max | mixed only: mean p90 p99 max", "corpus", "cps", "ascii");
    for f in files {
        let text = fs::read_to_string(&f).unwrap();
        let cps: Vec<u32> = text.chars().map(|c| c as u32).collect();
        let ascii = cps.iter().filter(|&&c| c < 128).count() as f64 / cps.len() as f64;
        let mut all = Vec::new();
        let mut mix = Vec::new();
        for w in cps.chunks_exact(64) {
            let b: BTreeSet<u32> = w.iter().map(|c| c >> 6).collect();
            all.push(b.len());
            mix.push(b.iter().filter(|&&x| mixed_block[x as usize]).count());
        }
        let stat = |v: &mut Vec<usize>| { v.sort(); let n = v.len(); (v.iter().sum::<usize>() as f64 / n as f64, v[n / 2], v[n * 9 / 10], v[n * 99 / 100], v[n - 1]) };
        let a = stat(&mut all);
        let m = stat(&mut mix);
        println!("{:>10} {:>8} {:>5.0}% | {:.2} {} {} {} {} | {:.2} {} {} {}", f.file_stem().unwrap().to_string_lossy(), cps.len(), 100.0 * ascii, a.0, a.1, a.2, a.3, a.4, m.0, m.2, m.3, m.4);
    }
}

/// Register-resident row cache: the last `k` mixed 64-blocks stay in zmm
/// registers (LRU). A window of 64 code points whose mixed blocks are all
/// cached needs `k` compares and `k` masked vpermb, no serial loop; count the
/// windows that miss and the blocks fetched.
fn cache() {
    let p = props();
    let hangul = |b: usize| (0xAC00 / 64..=0xD7A3 / 64).contains(&b);
    let mixed_block: Vec<bool> = (0..0x110000 / 64).map(|b| !hangul(b) && p[b * 64..b * 64 + 64].iter().any(|s| *s != p[b * 64])).collect();
    let mut files: Vec<_> = fs::read_dir("corpus").unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    println!("{:>8} | windows missing / fetches per 1000 windows, cache of k rows: k=2 3 4 6 8", "corpus");
    for f in files {
        let cps: Vec<u32> = fs::read_to_string(&f).unwrap().chars().map(|c| c as u32).collect();
        print!("{:>8} |", f.file_stem().unwrap().to_string_lossy());
        for k in [2usize, 3, 4, 6, 8] {
            let mut lru: Vec<u32> = Vec::new();
            let (mut miss_w, mut fetch, mut nw) = (0, 0, 0);
            for w in cps.chunks_exact(64) {
                nw += 1;
                let need: BTreeSet<u32> = w.iter().map(|c| c >> 6).filter(|&b| mixed_block[b as usize]).collect();
                let mut missed = false;
                for &b in &need {
                    if let Some(i) = lru.iter().position(|&x| x == b) { lru.remove(i); } else { missed = true; fetch += 1; }
                    lru.push(b);
                    if lru.len() > k { lru.remove(0); }
                }
                miss_w += missed as usize;
            }
            print!(" {:>4}/{:<4}", miss_w * 1000 / nw, fetch * 1000 / nw);
        }
        println!();
    }
}

/// The nine Brahmic blocks U+0900..U+0D7F keep ISCII's layout at the same
/// offset in each 128. How many offsets disagree with the majority class?
fn indic() {
    let p = props();
    let names = ["Deva", "Beng", "Guru", "Gujr", "Orya", "Taml", "Telu", "Knda", "Mlym"];
    // Compare on the reduced symbol (GCB, InCB) and on the joiner predicate alone.
    for (label, key) in [("full class", 0u8), ("joiner (Extend|ZWJ|SpacingMark)", 1), ("Linker", 2), ("Consonant", 3)] {
        let f = |s: Sym| -> u8 { match key { 0 => GCBS.iter().position(|g| *g == s.gcb).unwrap() as u8 * 4 + INCBS.iter().position(|g| *g == s.incb).unwrap() as u8, 1 => matches!(s.gcb, "Extend" | "ZWJ" | "SpacingMark") as u8, 2 => (s.incb == "Linker") as u8, _ => (s.incb == "Consonant") as u8 } };
        let mut dis = vec![0usize; 9];
        let mut table = [0u8; 128];
        for off in 0..128 {
            let mut c: BTreeMap<u8, usize> = BTreeMap::new();
            for s in 0..9 { *c.entry(f(p[0x900 + s * 128 + off])).or_default() += 1; }
            let maj = *c.iter().max_by_key(|(_, n)| **n).unwrap().0;
            table[off] = maj;
            for s in 0..9 { if f(p[0x900 + s * 128 + off]) != maj { dis[s] += 1; } }
        }
        println!("{label:34} offsets off the shared 128-table: {}", names.iter().zip(&dis).map(|(n, d)| format!("{n} {d}")).collect::<Vec<_>>().join(", "));
    }
}

fn formula_check() {
    let p = props();
    let syms: Vec<Sym> = p.iter().copied().collect::<BTreeSet<_>>().into_iter().collect();
    let (mut ok, mut bad) = (0usize, 0usize);
    for line in fs::read_to_string("ucd/GraphemeBreakTest.txt").unwrap().lines() {
        let l = line.split('#').next().unwrap().trim();
        if l.is_empty() { continue; }
        let toks: Vec<&str> = l.split_whitespace().collect();
        let cps: Vec<Sym> = toks.iter().skip(1).step_by(2).map(|t| p[u32::from_str_radix(t, 16).unwrap() as usize]).collect();
        let want: Vec<bool> = toks.iter().step_by(2).take(cps.len()).map(|t| *t == "÷").collect();
        if formula_breaks(&cps) == want { ok += 1 } else { bad += 1; if bad < 5 { eprintln!("FAIL {line}") } }
    }
    println!("GraphemeBreakTest via formula: {ok} ok, {bad} bad");

    // Random strings over the 19 classes; long runs of one class are likely so carries cross words.
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = |n: u64| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x % n };
    let (mut ok, mut bad) = (0usize, 0usize);
    for it in 0..300_000 {
        let len = 1 + rnd(if it % 10 == 0 { 600 } else { 140 }) as usize;
        let mut s = Vec::with_capacity(len);
        let alpha: Vec<Sym> = (0..1 + rnd(6)).map(|_| syms[rnd(syms.len() as u64) as usize]).collect();
        while s.len() < len {
            let c = if rnd(4) == 0 { syms[rnd(syms.len() as u64) as usize] } else { alpha[rnd(alpha.len() as u64) as usize] };
            for _ in 0..1 + if rnd(5) == 0 { rnd(90) } else { 0 } { if s.len() < len { s.push(c) } }
        }
        let (a, f) = (automaton_breaks(&s), formula_breaks(&s));
        if a == f { ok += 1 } else {
            bad += 1;
            if bad <= 3 { let i = a.iter().zip(&f).position(|(u, v)| u != v).unwrap(); eprintln!("MISMATCH len {len} at {i}: automaton {} formula {}; around {:?}", a[i], f[i], &s[i.saturating_sub(4)..(i + 2).min(len)]); }
        }
    }
    println!("random strings: {ok} ok, {bad} bad");
}

/// Writes src/tables.bin for the classifier, which the library is built with.
fn tables() {
    let out = table_bytes(&props());
    let t = zwj::classify::Tables::from_bytes(&out);
    fs::write("src/tables.bin", &out).unwrap();
    eprintln!("{} classes, {} distinct rows, {} of 1024 BMP blocks all Other", t.names.len(), t.rows.len(), t.bitmap.iter().map(|b| b.count_ones()).sum::<u32>());
}
