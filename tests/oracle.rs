//! The oracle. Three witnesses, each against the next: the test file of
//! UAX #29 against the rules written as a machine, the machine against the
//! formula, and the formula's scalar form against the AVX-512 passes; then
//! `unicode-segmentation` on real text, which shares no code with any of them.
//!
//! Needs `ucd/` (run `./fetch-ucd.sh`). The corpus test passes on an empty
//! `corpus/`, and the tests of the passes pass on a machine without
//! AVX-512: both say so on stderr.

use std::fs;
use unicode_segmentation::UnicodeSegmentation;
use zwj::classify::{Cache, Stats, Store, Tables, scalar, simd};
use zwj::pipeline::{Pass2, bufs, pass2_tables, pipeline, words};
use zwj::ucd::{Sym, automaton_breaks, classes, formula_breaks, props, table_bytes};

fn ucd() -> Vec<Sym> {
    assert!(fs::exists("ucd/GraphemeBreakTest.txt").unwrap(), "no ucd/: run ./fetch-ucd.sh");
    props()
}

/// The lines of GraphemeBreakTest.txt: code points, and whether a break
/// comes before each.
fn break_tests() -> Vec<(Vec<u32>, Vec<bool>)> {
    let file = fs::read_to_string("ucd/GraphemeBreakTest.txt").unwrap();
    let tests: Vec<_> = file.lines().filter_map(|line| {
        let l = line.split('#').next().unwrap().trim();
        if l.is_empty() { return None; }
        let toks: Vec<&str> = l.split_whitespace().collect();
        let cps: Vec<u32> = toks.iter().skip(1).step_by(2).map(|t| u32::from_str_radix(t, 16).unwrap()).collect();
        let want = toks.iter().step_by(2).take(cps.len()).map(|t| *t == "÷").collect();
        Some((cps, want))
    }).collect();
    assert!(tests.len() > 500, "GraphemeBreakTest.txt has {} tests", tests.len());
    tests
}

fn xorshift(seed: u64) -> impl FnMut(u64) -> u64 {
    let mut x = seed;
    move |n| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x % n }
}

/// Strings over the classes, with long runs of one class so that carries
/// cross words of 64.
fn random_classes(syms: &[Sym], rnd: &mut impl FnMut(u64) -> u64, max: u64) -> Vec<Sym> {
    let len = 1 + rnd(max) as usize;
    let any = |rnd: &mut dyn FnMut(u64) -> u64| syms[rnd(syms.len() as u64) as usize];
    let alpha: Vec<Sym> = (0..1 + rnd(6)).map(|_| any(rnd)).collect();
    let mut s = Vec::with_capacity(len);
    while s.len() < len {
        let c = if rnd(4) == 0 { any(rnd) } else { alpha[rnd(alpha.len() as u64) as usize] };
        for _ in 0..1 + if rnd(5) == 0 { rnd(90) } else { 0 } { if s.len() < len { s.push(c) } }
    }
    s
}

#[test]
fn machine_passes_the_break_test() {
    let p = ucd();
    for (cps, want) in break_tests() {
        let syms: Vec<Sym> = cps.iter().map(|&c| p[c as usize]).collect();
        assert_eq!(automaton_breaks(&syms), want, "{cps:04X?}");
    }
}

#[test]
fn formula_passes_the_break_test() {
    let p = ucd();
    for (cps, want) in break_tests() {
        let syms: Vec<Sym> = cps.iter().map(|&c| p[c as usize]).collect();
        assert_eq!(formula_breaks(&syms), want, "{cps:04X?}");
    }
}

#[test]
fn formula_agrees_with_the_machine() {
    let syms = classes(&ucd());
    let mut rnd = xorshift(0x9E37_79B9_7F4A_7C15);
    for it in 0..300_000 {
        let s = random_classes(&syms, &mut rnd, if it % 10 == 0 { 600 } else { 140 });
        let (a, f) = (automaton_breaks(&s), formula_breaks(&s));
        if a != f {
            let i = a.iter().zip(&f).position(|(u, v)| u != v).unwrap();
            panic!("string {it}, position {i}: machine {}, formula {}; around {:?}", a[i], f[i], &s[i.saturating_sub(4)..(i + 2).min(s.len())]);
        }
    }
}

// The passes.

struct Kernel { p: Vec<Sym>, t: Tables, q: Pass2, k: zwj::kernel::Tables, resets: Vec<bool> }

/// None, and a line on stderr, where the passes cannot run.
fn kernel() -> Option<Kernel> {
    let have = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("avx512vbmi2") && is_x86_feature_detected!("avx512bitalg") && is_x86_feature_detected!("bmi2");
    if !have { eprintln!("skipped: no AVX-512 VBMI, VBMI2, BITALG and BMI2 here"); return None; }
    let p = ucd();
    let t = Tables::from_bytes(&table_bytes(&p));
    let q = pass2_tables(&t, &words(&t));
    let (k, resets) = (zwj::kernel::Tables::new(&p), zwj::clusters::resets(&t.names));
    Some(Kernel { p, t, q, k, resets })
}

fn offsets(bounds: &[u64]) -> Vec<usize> {
    bounds.iter().enumerate().flat_map(|(c, &x)| (0..64).filter(move |i| x >> i & 1 == 1).map(move |i| 64 * c + i)).collect()
}

/// Cluster starts by the three passes, and by the kernel with the passes after it.
fn starts(k: &Kernel, text: &str) -> Vec<usize> {
    let mut b = bufs(text);
    pipeline(&k.t, &k.q, text, &mut b, &mut Stats::default());
    let three = offsets(&b.bounds);
    assert_eq!(direct_starts(k, text), three, "direct, {} bytes", text.len());
    three
}

/// Cluster starts by the three passes alone.
fn three_passes(k: &Kernel, text: &str) -> Vec<usize> {
    let mut b = bufs(text);
    pipeline(&k.t, &k.q, text, &mut b, &mut Stats::default());
    offsets(&b.bounds)
}

/// Cluster starts by the kernel and the three passes on what it leaves.
fn direct_starts(k: &Kernel, text: &str) -> Vec<usize> {
    let mut b = bufs(text);
    unsafe { zwj::pipeline::direct(&k.t, &k.q, &k.k, &k.resets, text, &mut b, &mut Stats::default(), &mut Cache::new(), &mut 0) };
    offsets(&b.bounds)
}

fn machine_starts(p: &[Sym], text: &str) -> Vec<usize> {
    let syms: Vec<Sym> = text.chars().map(|c| p[c as usize]).collect();
    text.char_indices().zip(automaton_breaks(&syms)).filter(|(_, b)| *b).map(|((i, _), _)| i).collect()
}

#[test]
fn classifier_knows_every_code_point() {
    let Some(k) = kernel() else { return };
    // Every scalar value in order, then every one next to a far neighbour,
    // so that the row cache both hits and misses.
    let mut text: String = (0..=0x10FFFFu32).filter_map(char::from_u32).collect();
    let mut rnd = xorshift(0x2545_F491_4F6C_DD1D);
    for _ in 0..400_000 { if let Some(c) = char::from_u32(rnd(0x110000) as u32) { text.push(c) } }
    let len = text.len();
    let mut buf = vec![0u8; 4];
    buf.extend_from_slice(text.as_bytes());
    buf.extend_from_slice(&[0u8; 128]);
    let (mut want, mut got) = (vec![0u8; len], vec![0u8; buf.len()]);
    scalar(&k.t, &text, &mut want);
    unsafe { simd(&k.t, &buf, len, &mut Store(&mut got), &mut Stats::default()) };
    for (i, c) in text.char_indices() {
        let e = i + c.len_utf8() - 1;
        assert_eq!(got[e], want[e], "U+{:04X} at byte {e}: {} is {}", c as u32, k.t.names[got[e] as usize], k.t.names[want[e] as usize]);
    }
}

#[test]
fn passes_pass_the_break_test() {
    let Some(k) = kernel() else { return };
    for (cps, want) in break_tests() {
        let Some(text) = cps.iter().map(|&c| char::from_u32(c)).collect::<Option<String>>() else { continue };
        let want: Vec<usize> = text.char_indices().zip(&want).filter(|(_, b)| **b).map(|((i, _), _)| i).collect();
        assert_eq!(starts(&k, &text), want, "{cps:04X?}");
    }
}

/// A few code points of every class, one of each UTF-8 length where the
/// class has them, so that the strings are random in bytes as well.
fn samples(k: &Kernel) -> Vec<Vec<char>> {
    classes(&k.p).iter().map(|s| {
        let mut v = Vec::new();
        for lo in [0u32, 0x80, 0x800, 0x10000] {
            v.extend((lo..0x110000).filter_map(char::from_u32).filter(|&c| k.p[c as usize] == *s).take(3));
        }
        v
    }).collect()
}

fn random_text(syms: &[Sym], of: &[Vec<char>], rnd: &mut impl FnMut(u64) -> u64, max: u64) -> String {
    let s = random_classes(syms, rnd, max);
    s.iter().map(|x| { let v = &of[syms.iter().position(|y| y == x).unwrap()]; v[rnd(v.len() as u64) as usize] }).collect()
}

#[test]
fn passes_agree_with_the_machine() {
    let Some(k) = kernel() else { return };
    let (syms, of) = (classes(&k.p), samples(&k));
    let mut rnd = xorshift(0xD6E8_FEB8_6659_FD93);
    assert_eq!(starts(&k, ""), [0usize; 0]);
    for it in 0..20_000 {
        let text = random_text(&syms, &of, &mut rnd, if it % 10 == 0 { 3000 } else { 200 });
        assert_eq!(starts(&k, &text), machine_starts(&k.p, &text), "string {it}: {:04X?}", text.chars().map(|c| c as u32).collect::<Vec<_>>());
    }
}

/// A stretch entered after a mark: the scan the mark is in the middle of is
/// not lost, at any offset of the end of the run before it.
#[test]
fn stretch_after_a_mark_keeps_the_scan() {
    let Some(k) = kernel() else { return };
    for seq in ["\u{1F469}\u{FE0F}\u{200D}\u{1F467}", "\u{915}\u{93C}\u{94D}\u{915}", "\u{915}\u{94D}\u{93C}\u{93C}\u{915}\u{94D}\u{1000}", "\u{915}\u{94D}\u{301}\u{915}", "\u{915}\u{94D}\u{200C}\u{915}", "\u{915}\u{94D}\u{93E}\u{915}", "\u{1F469}\u{301}\u{301}\u{200D}\u{1F467}"] {
        for pad in 0..130 {
            let text = format!("{}{seq}{}", "x".repeat(300 + pad), "y".repeat(300));
            assert_eq!(direct_starts(&k, &text), three_passes(&k, &text), "{seq:?} pad {pad}");
        }
    }
    // Chunks of marks alone before the stretch: the scan is in the middle of them all.
    let marks = format!("\u{1F469}{}\u{200D}\u{1F467}", "\u{93C}".repeat(400));
    for pad in 0..130 {
        let text = format!("{}{marks}{}", "x".repeat(300 + pad), "y".repeat(300));
        assert_eq!(direct_starts(&k, &text), three_passes(&k, &text), "marks, pad {pad}");
    }
    // A conjunct open over the end of a word of chunks, into a chunk of two scripts.
    for pad in 0..12 {
        let text = format!("{}\u{915}\u{94D}\u{915}{}{}", "x".repeat(4084 + pad), "я".repeat(40), "y".repeat(300));
        assert_eq!(direct_starts(&k, &text), three_passes(&k, &text), "word, pad {pad}");
    }
}

/// A stretch is entered after no linker, a mark or not: three linkers are
/// letters (U+1CF5, U+1CF6, U+11A3A), and a stretch that steps back over
/// chunks of flags to start after one would lose the conjunct it opens.
#[test]
fn stretch_after_a_linker_that_is_no_mark_keeps_the_scan() {
    let Some(k) = kernel() else { return };
    let flags = "\u{1F1E8}\u{1F1FF}".repeat(60);
    for linker in ["\u{11A3A}", "\u{1CF5}", "\u{1CF6}", "\u{94D}"] {
        for between in ["", "\u{200D}"] {
            for pad in 0..130 {
                let text = format!("{}{linker}{between}\u{915}{flags}\u{600}{}", "x".repeat(300 + pad), "y".repeat(300));
                assert_eq!(direct_starts(&k, &text), three_passes(&k, &text), "{linker:?} {between:?} pad {pad}");
            }
        }
    }
}

/// A chunk of joiners alone hands a conjunct on as it was handed it, or
/// the chunk of one script after it would not know of the linker before.
/// Marks of other kinds among the joiners change nothing.
#[test]
fn conjunct_through_a_chunk_of_joiners_stays_open() {
    let Some(k) = kernel() else { return };
    for marks in ["\u{200D}", "\u{200D}\u{FE0F}", "\u{200D}\u{301}", "\u{200D}\u{200D}\u{1F3FB}"] {
        for n in [22, 23, 24, 30, 43, 44, 45, 66, 90] {
            for pad in 0..130 {
                let text = format!("{}\u{915}\u{94D}{}\u{915}{}", "x".repeat(300 + pad), marks.repeat(n), "y".repeat(300));
                assert_eq!(direct_starts(&k, &text), three_passes(&k, &text), "{marks:?} {n} times, pad {pad}");
            }
        }
    }
}

/// A mark after a control starts a cluster, after anything else it does not,
/// at every offset in a chunk and across its end, and the kernel takes
/// every chunk itself: the controls of ASCII it sees in the bytes, the
/// others in their blocks.
#[test]
fn a_mark_after_a_control_starts_a_cluster() {
    let Some(k) = kernel() else { return };
    for before in ['a', '\n', '\u{7F}', '\u{85}', '\u{AD}', '\u{61C}', 'é', '中', '\u{200B}', '\u{FEFF}', '\u{E0001}'] {
        for mark in ['\u{301}', '\u{E34}', '\u{3099}'] {
            for pad in 0..70 {
                for fill in ["x", "я", "中"] {
                    let text = format!("{}{before}{mark}{}", fill.repeat(60 + pad), "y".repeat(200));
                    assert_eq!(direct_starts(&k, &text), three_passes(&k, &text), "{before:?} {mark:?} after {} of {fill}", 60 + pad);
                    let (mut b, mut stretches) = (bufs(&text), 0);
                    unsafe { zwj::pipeline::direct(&k.t, &k.q, &k.k, &k.resets, &text, &mut b, &mut Stats::default(), &mut Cache::new(), &mut stretches) };
                    assert_eq!(stretches, 0, "{before:?} {mark:?} after {} of {fill}: left to the passes", 60 + pad);
                }
            }
        }
    }
}

/// Prepend takes the boundary after it away, but before a control; of two
/// bytes and of four, one and several, before every kind of code point, at
/// every offset in a chunk and across its end. And the kernel takes every
/// chunk itself.
#[test]
fn prepend_takes_the_boundary_after_it() {
    let Some(k) = kernel() else { return };
    for pre in ["\u{600}", "\u{110BD}", "\u{600}\u{605}", "\u{11A3A}\u{6DD}\u{110CD}", "\u{D4E}"] {
        for after in ["a", "\n", "\r\n", "\u{7F}", "\u{85}", "\u{200B}", "\u{E0001}", "\u{301}", "\u{200D}", "é", "中", "क\u{94D}क", "한", "👩\u{200D}🚀", "🇨🇿", "\u{600}", "\u{1F3FD}"] {
            for pad in 0..70 {
                for fill in ["x", "я", "中"] {
                    let text = format!("{}{pre}{after}{}", fill.repeat(58 + pad), "y".repeat(200));
                    assert_eq!(direct_starts(&k, &text), machine_starts(&k.p, &text), "{pre:?} {after:?} after {} of {fill}", 58 + pad);
                    let (mut b, mut stretches) = (bufs(&text), 0);
                    unsafe { zwj::pipeline::direct(&k.t, &k.q, &k.k, &k.resets, &text, &mut b, &mut Stats::default(), &mut Cache::new(), &mut stretches) };
                    assert_eq!(stretches, 0, "{pre:?} {after:?} after {} of {fill}: left to the passes", 58 + pad);
                }
            }
        }
    }
}

/// Hangul, as jamo and as syllables and as both: every pair of the five
/// classes, of each block that has them and of the vowels of four bytes,
/// at every offset in a chunk and across its end, with a mark and with
/// nothing between. And the kernel takes every chunk itself.
#[test]
fn hangul_joins_by_its_phases() {
    let Some(k) = kernel() else { return };
    let of = ["\u{1100}", "\u{115F}", "\u{A960}", "\u{A97C}", "\u{1160}", "\u{11A7}", "\u{D7B0}", "\u{D7C6}", "\u{16D63}", "\u{16D6A}", "\u{11A8}", "\u{11FF}", "\u{D7CB}", "\u{D7FB}",
        "\u{AC00}", "\u{AC1C}", "\u{D788}", "\u{AC01}", "\u{B300}", "\u{C000}", "\u{D7A3}", "\u{D79D}"];
    for a in of {
        for b in of {
            for (pad, fill) in (0..70).flat_map(|pad| ["x", "한", "中"].map(|f| (pad, f))) {
                for between in ["", "\u{301}"] {
                    let text = format!("{}{a}{between}{b}{b}{a}{}", fill.repeat(58 + pad), "y".repeat(200));
                    assert_eq!(direct_starts(&k, &text), machine_starts(&k.p, &text), "{a:?} {between:?} {b:?} after {} of {fill}", 58 + pad);
                    let (mut bf, mut stretches) = (bufs(&text), 0);
                    unsafe { zwj::pipeline::direct(&k.t, &k.q, &k.k, &k.resets, &text, &mut bf, &mut Stats::default(), &mut Cache::new(), &mut stretches) };
                    assert_eq!(stretches, 0, "{a:?} {b:?} after {} of {fill}: left to the passes", 58 + pad);
                }
            }
        }
    }
}

/// Long stretches the kernel takes, of every UTF-8 length and with the line
/// ends in them, and between them short ones of anything: every way into a
/// stretch and out of it, at every byte of a chunk.
#[test]
fn levels_agree_with_the_machine() {
    let Some(k) = kernel() else { return };
    let (syms, of) = (classes(&k.p), samples(&k));
    let plain: Vec<char> = "a z\n\r.é©яд—、むﾊ中あア한힣😀🙂\u{20000}".chars().collect();
    let mut rnd = xorshift(0x8EBC_6AF0_9C88_C6E3);
    for it in 0..3_000 {
        let mut text = String::new();
        for _ in 0..1 + rnd(6) {
            let one = plain[rnd(plain.len() as u64) as usize];
            let mixed = rnd(3) == 0;
            for _ in 0..rnd(700) { text.push(if mixed { plain[rnd(plain.len() as u64) as usize] } else { one }); }
            let burst = 1 + rnd(40);
            text.push_str(&random_text(&syms, &of, &mut rnd, burst));
        }
        assert_eq!(direct_starts(&k, &text), machine_starts(&k.p, &text), "string {it}: {:04X?}", text.chars().map(|c| c as u32).collect::<Vec<_>>());
    }
}

#[test]
fn corpus_agrees_with_unicode_segmentation() {
    let Some(k) = kernel() else { return };
    let mut files: Vec<_> = fs::read_dir("corpus").into_iter().flatten().map(|e| e.unwrap().path()).collect();
    files.sort();
    if files.is_empty() { eprintln!("skipped: corpus/ is empty; any UTF-8 text will do"); }
    for f in files {
        let text = fs::read_to_string(&f).unwrap();
        let ours = starts(&k, &text);
        assert_eq!(ours, machine_starts(&k.p, &text), "{}: the machine", f.display());
        let theirs: Vec<usize> = text.grapheme_indices(true).map(|(i, _)| i).collect();
        assert_eq!(ours.len(), theirs.len(), "{}: clusters", f.display());
        assert!(ours == theirs, "{}: first difference at byte {:?}", f.display(), ours.iter().zip(&theirs).find(|(a, b)| a != b));
    }
}

/// A long text of paragraphs, each over a few classes of `pool`: of a class
/// one code point, three or forty, alone or in runs, the same one over or
/// others of its class; and between paragraphs now and then a run of plain
/// text. Long, so that the kernel has runs of chunks to take and stretches
/// to leave between them; in runs, so that a scan crosses chunks.
fn random_paragraphs(k: &Kernel, pool: &[Sym], seed: u64, bytes: usize) -> String {
    let mut rnd = xorshift(seed);
    let of = |s: Sym| -> Vec<char> { (0..0x110000u32).filter_map(char::from_u32).filter(|&c| k.p[c as usize] == s).collect() };
    let all: Vec<Vec<char>> = pool.iter().map(|&s| of(s)).collect();
    let mut text = String::with_capacity(bytes + 4096);
    while text.len() < bytes {
        // The classes of the paragraph, and of each the code points it is written with.
        let alpha: Vec<(usize, Vec<char>)> = (0..1 + rnd(6)).map(|_| {
            let c = rnd(pool.len() as u64) as usize;
            (c, (0..[1, 3, 40][rnd(3) as usize]).map(|_| all[c][rnd(all[c].len() as u64) as usize]).collect())
        }).collect();
        for _ in 0..20 + rnd(380) {
            let few;
            let from: &[char] = if rnd(5) != 0 { few = &alpha[rnd(alpha.len() as u64) as usize].1; few } else { &all[rnd(pool.len() as u64) as usize] };
            let n = 1 + if rnd(5) == 0 { rnd(90) } else { 0 };
            let one = from[rnd(from.len() as u64) as usize];
            let same = rnd(2) == 0;
            for _ in 0..n { text.push(if same { one } else { from[rnd(from.len() as u64) as usize] }); }
        }
        if rnd(3) == 0 {
            let plain = ["a", "x y z ", "\n", "\r\n", "中"][rnd(5) as usize];
            for _ in 0..[1, 5, 70, 300][rnd(4) as usize] { text.push_str(plain); }
        }
    }
    text
}

/// Random texts, long ones, against `unicode-segmentation`: every class;
/// the classes the kernel may take a chunk of; what an emoji is spelled
/// with; the scripts with conjuncts; and conjuncts among flags, of which
/// there are more texts: a stretch entered after a linker that is a letter
/// came up in one of forty.
#[test]
fn random_texts_agree_with_unicode_segmentation() {
    let Some(k) = kernel() else { return };
    let every = classes(&k.p);
    let calm: Vec<Sym> = every.iter().copied().filter(|s| !matches!(s.gcb, "Prepend" | "L" | "V" | "T" | "LV" | "LVT" | "Control" | "CR" | "LF")).collect();
    let pick = |f: &dyn Fn(&Sym) -> bool| -> Vec<Sym> { calm.iter().copied().filter(f).collect() };
    let pools = [
        ("every class", 2, every.clone()),
        ("calm", 2, calm.clone()),
        ("emoji", 2, pick(&|s| matches!(s.gcb, "Regional_Indicator" | "ZWJ" | "Extend" | "Other"))),
        ("conjuncts", 2, pick(&|s| s.incb != "None" || matches!(s.gcb, "SpacingMark" | "Other"))),
        ("conjuncts and flags", 24, pick(&|s| s.incb != "None" || s.pict || s.gcb == "Regional_Indicator")),
    ];
    for (n, (name, texts, pool)) in pools.iter().enumerate() {
        for round in 0..*texts {
            let text = random_paragraphs(&k, pool, 0x9E37_79B9_7F4A_7C15 ^ (16 * n as u64 + round + 1), 3 << 20);
            let theirs: Vec<usize> = text.grapheme_indices(true).map(|(i, _)| i).collect();
            for (way, ours) in [("direct", direct_starts(&k, &text))] {
                let first = ours.iter().zip(&theirs).find(|(a, b)| a != b).map(|(a, b)| *a.min(b));
                let around = |i: usize| text[text.floor_char_boundary(i.saturating_sub(24))..text.ceil_char_boundary((i + 8).min(text.len()))].chars().map(|c| format!("{:04X}", c as u32)).collect::<Vec<_>>().join(" ");
                assert!(ours == theirs, "{name}, text {round}, {way}: {} clusters, theirs {}; first apart at byte {first:?}, around it {}", ours.len(), theirs.len(), first.map_or(String::new(), around));
            }
        }
    }
}

/// Emoji as they are spelled, between words, at every offset of a chunk and
/// over the end of a word of chunks: the kernel takes the chunks, and what
/// it says of them is what the machine says. A joiner between pictographs
/// the lookup has and ones it has not, Extend of each kind before a joiner,
/// what is no pictograph on either side, flags in runs of every parity,
/// keycaps, tags, a mark after a control, and a text of another script
/// around them.
#[test]
fn kernel_takes_emoji() {
    let Some(k) = kernel() else { return };
    let seqs = [
        "👩\u{200D}🚀", "👨🏽\u{200D}❤\u{FE0F}\u{200D}💋\u{200D}👨🏻", "🏃\u{200D}♀\u{FE0F}", "🙂\u{200D}↔\u{FE0F}", "🏳\u{FE0F}\u{200D}🌈", "🐦\u{200D}⬛",
        "©\u{200D}®", "〰\u{200D}㊗", "a\u{200D}👩", "👩\u{200D}a", "👩\u{200D}\u{200D}👩", "\u{200D}👩", "👩\u{301}\u{200D}👩", "👩\u{FE0F}🏽\u{20E3}\u{200D}👩",
        "👩\u{E0067}\u{200D}👩", "я\u{200D}👩", "👩\u{200D}я", "🇨🇿", "🇨🇿🇩", "🇨🇿🇩🇪", "🇨\u{200D}🇿", "🇨\u{FE0F}🇿", "🇨🇿🇩🇪🇫🇷🇬🇧🇮", "🏴\u{E0067}\u{E0062}\u{E0065}\u{E006E}\u{E0067}\u{E007F}",
        "1\u{FE0F}\u{20E3}", "#\u{20E3}", "\n\u{200D}👩", "\u{85}\u{FE0F}", "🆎", "🇥", "🏼", "ก\u{E34}\u{200D}👩", "한\u{200D}👩", "👩\u{200D}中",
        // A spacing mark is no Extend; and runs longer than a chunk, of flags, of Extend and of joiners.
        "👩\u{E33}\u{200D}👩", "🇨🇿🇩🇪🇫🇷🇬🇧🇮🇹🇯🇵🇰🇷🇱🇹🇲🇽🇳🇱🇵", "👩\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{FE0F}\u{200D}👩",
        "👩\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}\u{200D}👩",
    ];
    let mut rnd = xorshift(11);
    let (mut taken, mut chunks) = (0, 0);
    for round in 0..600 {
        // Words short enough that most chunks hold an emoji, long enough that some do not.
        let mut text = "x".repeat(round % 67);
        while text.len() < 64 * 130 {
            for _ in 0..1 + rnd(3) { text.push_str(seqs[rnd(seqs.len() as u64) as usize]); }
            text.push_str(&"word ".repeat(rnd(4) as usize)[..]);
            if rnd(5) == 0 { text.push_str("слово "); }
        }
        let want = machine_starts(&k.p, &text);
        assert_eq!(direct_starts(&k, &text), want, "round {round}");
        // The kernel alone: a chunk it takes after another it takes is the machine's.
        let n = text.len().div_ceil(64);
        let (b, mut bounds, mut good) = (bufs(&text), vec![0u64; n], vec![0u64; n.div_ceil(64)]);
        unsafe { zwj::kernel::kernel(&k.k, &b.buf, zwj::pipeline::BEFORE, n, &mut bounds, &mut good) };
        for c in 1..n - 1 {
            if good[c / 64] >> (c % 64) & 1 == 0 || good[(c - 1) / 64] >> ((c - 1) % 64) & 1 == 0 { continue; }
            let mut m = 0u64;
            for &i in want.iter().filter(|&&i| i / 64 == c) { m |= 1 << (i % 64); }
            assert_eq!(bounds[c], m, "round {round}, chunk {c}: {:?}", &text[text.floor_char_boundary(64 * c - 8)..text.ceil_char_boundary((64 * c + 72).min(text.len()))]);
            taken += 1;
        }
        chunks += n;
    }
    // Every chunk but the first and the last of a text, which are not asked.
    assert_eq!(taken + 2 * 600, chunks);
    // A joiner that ends a word of chunks, and a conjunct open into a chunk with an emoji in it.
    for a in 0..3 {
        let text = format!("{}👩\u{200D}🚀{}", "x".repeat(64 * 64 + a - 7), " word".repeat(40));
        assert_eq!(direct_starts(&k, &text), machine_starts(&k.p, &text), "{a}");
    }
    let text = format!("{}क\u{94D}क 👩\u{200D}🚀{}", "x".repeat(64 * 3 - 6), " word".repeat(40));
    assert_eq!(direct_starts(&k, &text), machine_starts(&k.p, &text));
}

/// The padding around the text is read, not trusted: with bytes of a text
/// in it, the ends of the characters before and the starts of the ones
/// after, the pass says what it says with zeros, but for the first byte,
/// where the zeros stand for the start of the text. So a pass can run on a
/// part of a text where it lies, with the text around it for padding.
#[test]
fn padding_is_read_not_trusted() {
    let Some(k) = kernel() else { return };
    let run = |text: &str, front: &[u8], back: &[u8]| {
        let mut b = bufs(text);
        let n = b.buf.len();
        b.buf[..4].copy_from_slice(front);
        for (i, x) in b.buf[n - 128..].iter_mut().enumerate() { *x = back[i % back.len()]; }
        unsafe { zwj::pipeline::direct(&k.t, &k.q, &k.k, &k.resets, text, &mut b, &mut Stats::default(), &mut Cache::new(), &mut 0) };
        let mut bits: Vec<u64> = b.bounds[..text.len().div_ceil(64)].to_vec();
        if let Some(w) = bits.first_mut() { *w |= 1; }
        bits
    };
    let fronts: [&[u8]; 9] = [&[b'a', b'a', 0xE1, 0x84], b"abcd", b"abc\r", &[b'a', 0xE2, 0x80, 0x8D], &[0xF0, 0x9F, 0x87, 0xA8], &[b'a', b'a', 0xCC, 0x81], &[b'a', 0xE0, 0xA5, 0x8D], &[0xF0, 0x9F, 0x9A, 0x80], &[0x81, 0xE2, 0x80, 0x8D]];
    let backs: [&[u8]; 8] = [b"abcd", b"\n", &[0xCC, 0x81], &[0xE2, 0x80, 0x8D, 0xF0, 0x9F, 0x9A, 0x80], &[0xF0, 0x9F, 0x87, 0xA8], &[0xE1, 0x85, 0xA1], &[0xE0, 0xA5, 0x8D, 0xE0, 0xA4, 0x95], &[0xF0, 0x9F, 0x8F, 0xBD]];
    let parts = ["word ", "e\u{301}", "🇨🇿", "🇩", "👩🏽\u{200D}🚀", "👩\u{200D}", "क\u{94D}ष", "क\u{94D}", "한", "ᄀ", "\u{1161}", "\r", "\n", "\u{301}", "\u{200D}", "🚀", "中文", "\u{600}"];
    let mut seed = 21u64;
    let mut rnd = move |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n as u64) as usize };
    let mut texts = Vec::new();
    for _ in 0..1500 {
        let (mut text, len) = (String::new(), [3, 60, 70, 200, 5000][rnd(5)]);
        while text.len() < len { text.push_str(parts[rnd(parts.len())]); }
        texts.push(text);
    }
    for e in fs::read_dir("corpus").into_iter().flatten() {
        let one = fs::read_to_string(e.unwrap().path()).unwrap();
        for _ in 0..60 {
            let a = one.floor_char_boundary(rnd(one.len()));
            texts.push(one[a..one.floor_char_boundary((a + rnd(9000)).min(one.len()))].to_string());
        }
    }
    for text in &texts {
        let clean = run(text, &[0; 4], &[0]);
        for front in fronts { assert!(run(text, front, &[0]) == clean, "{front:x?} before {text:?}"); }
        for back in backs { assert!(run(text, &[0; 4], back) == clean, "{back:x?} after {text:?}"); }
    }
}

/// The arrays a pass works in are written before they are read: after a
/// longer text of another script, and full of ones, they give what new
/// ones give. So they can be kept from one text to the next.
#[test]
fn work_arrays_are_written_before_they_are_read() {
    let Some(k) = kernel() else { return };
    let parts = ["word ", "e\u{301}", "🇨🇿", "🇩", "👩🏽\u{200D}🚀", "क\u{94D}ष", "한", "ᄀ", "\r\n", "\u{301}", "🚀", "中文", "\u{600}", "สวัสดี"];
    let mut seed = 33u64;
    let mut rnd = move |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n as u64) as usize };
    let mut texts = vec![String::new()];
    for _ in 0..3000 {
        let (mut text, len, few) = (String::new(), [1, 60, 70, 300, 5000, 20000][rnd(6)], [rnd(parts.len()), rnd(parts.len())]);
        while text.len() < len { text.push_str(parts[if rnd(5) == 0 { rnd(parts.len()) } else { few[rnd(2)] }]); }
        texts.push(text);
    }
    texts.extend(fs::read_dir("corpus").into_iter().flatten().map(|e| fs::read_to_string(e.unwrap().path()).unwrap()));
    let mut kept = zwj::pipeline::Bufs::default();
    for (i, text) in texts.iter().enumerate() {
        kept.copy(text);
        // Every third time over ones, else over what the text before left.
        if i % 3 == 0 {
            kept.cps.fill(0xFF);
            for v in [&mut kept.starts, &mut kept.brk, &mut kept.plain, &mut kept.fast] { v.fill(!0); }
        }
        unsafe { zwj::pipeline::direct(&k.t, &k.q, &k.k, &k.resets, text, &mut kept, &mut Stats::default(), &mut Cache::new(), &mut 0) };
        assert_eq!(kept.bounds.len(), text.len().div_ceil(64));
        assert!(offsets(&kept.bounds) == direct_starts(&k, text), "text {i} of {} bytes", text.len());
    }
}
