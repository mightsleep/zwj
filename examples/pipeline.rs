//! Times the kernel, checks it against `unicode-segmentation`, and with
//! `LIBS=1` compares it with every Rust segmenter at hand.
//!
//! A text passed over and over is a text the branch predictor knows by
//! heart, and the numbers of such a run are of a machine that has read the
//! text before: up to twice what it does on one it has not. So next to
//! each there is a line for a new text, the pieces of the corpus in an
//! order they were never in, 16 MiB of it. That one is the number to quote.
#[cfg(target_arch = "x86_64")]
use std::time::Instant;
#[cfg(target_arch = "x86_64")]
use std::{env, fs, hint::black_box};
#[cfg(target_arch = "x86_64")]
use unicode_segmentation::UnicodeSegmentation;
#[cfg(target_arch = "x86_64")]
use zwj::kernel::Tables;
#[cfg(target_arch = "x86_64")]
use zwj::pipeline::*;

#[cfg(target_arch = "x86_64")]
fn bench(reps: usize, mut f: impl FnMut() -> usize) -> (f64, usize) {
    let mut r = 0;
    let t0 = Instant::now();
    for _ in 0..reps { r = black_box(f()); }
    (t0.elapsed().as_secs_f64(), r)
}

/// A text of the corpus's kind that no predictor has seen: its lines, the
/// long ones cut, in a new order for every copy, to 16 MiB.
#[cfg(target_arch = "x86_64")]
fn new_text(text: &str) -> String {
    let mut pieces = Vec::new();
    for line in text.split_inclusive('\n') {
        let mut rest = line;
        while rest.len() > 400 { let (a, b) = rest.split_at(rest.ceil_char_boundary(200)); pieces.push(a); rest = b; }
        pieces.push(rest);
    }
    let (mut out, mut seed) = (String::with_capacity((16 << 20) + text.len()), 0x9E3779B97F4A7C15u64);
    while out.len() < 16 << 20 {
        for i in (1..pieces.len()).rev() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; pieces.swap(i, seed as usize % (i + 1)); }
        pieces.iter().for_each(|p| out.push_str(p));
    }
    out
}

/// The best of five runs, in GB/s.
#[cfg(target_arch = "x86_64")]
fn best(len: usize, mut f: impl FnMut()) -> f64 {
    (0..5).map(|_| { let t0 = Instant::now(); f(); len as f64 / 1e9 / t0.elapsed().as_secs_f64() }).fold(0.0, f64::max)
}

#[cfg(target_arch = "x86_64")]
fn main() {
    let k = Tables::from_classes(&zwj::classify::load());
    let libs = std::env::var_os("LIBS").is_some();
    if libs { println!("{:>6} | {:>6} | {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} | counts differ", "corpus", "zwj", "xutf", "fastgs", "finl", "icu4x", "bstr", "useg"); }
    else { println!("{:>6} {:>8} | GB/s: zwj, on a new text | xutf | unicode-seg | clusters as unicode-segmentation", "corpus", "bytes"); }
    for f in env::args().skip(1) {
        let text = fs::read_to_string(&f).unwrap();
        let name = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().to_string();
        if libs { compare(&k, &name, &text) } else { time(&k, &name, &text) }
    }
}

#[cfg(target_arch = "x86_64")]
fn time(k: &Tables, name: &str, text: &str) {
    let len = text.len();
    let mut b = bufs(text);
    unsafe { direct(k, text, &mut b) };
    let ours = b.bounds.iter().enumerate().flat_map(|(c, &x)| (0..64).filter(move |i| x >> i & 1 == 1).map(move |i| 64 * c + i));
    let same = ours.eq(text.grapheme_indices(true).map(|(i, _)| i));
    let reps = (300_000_000 / len).max(3);
    let gb = (len * reps) as f64 / 1e9;
    let (tk, _) = bench(reps, || unsafe { direct(k, black_box(text), &mut b) });
    let (tx, _) = bench(reps, || xutf::graphemes_str(black_box(text)).count());
    let (tu, _) = bench(reps / 20 + 1, || black_box(text).graphemes(true).count());
    let new = new_text(text);
    let mut nb = bufs(&new);
    let on_new = best(new.len(), || { black_box(unsafe { direct(k, black_box(&new), &mut nb) }); });
    let same_new = unsafe { direct(k, &new, &mut nb) } == new.graphemes(true).count();
    println!("{name:>6} {len:>8} | {:>6.2} {on_new:>6.2} | {:>6.2} | {:>5.2} | {}", gb / tk, gb / tx, (len * (reps / 20 + 1)) as f64 / 1e9 / tu, same && same_new);
}

/// Every Rust segmenter at hand: GB/s and cluster counts.
#[cfg(target_arch = "x86_64")]
fn compare(k: &Tables, name: &str, text: &str) {
    use bstr::ByteSlice;
    let icu = icu_segmenter::GraphemeClusterSegmenter::new();
    let len = text.len();
    let mut b = bufs(text);
    let reps = (200_000_000 / len).max(3);
    let gb = (len * reps) as f64 / 1e9;
    let mut res: Vec<(f64, usize)> = Vec::new();
    let mut run = |f: &mut dyn FnMut() -> usize| { let (s, n) = bench(reps, f); res.push((gb / s, n)); };
    run(&mut || unsafe { direct(k, black_box(text), &mut b) });
    run(&mut || xutf::graphemes_str(black_box(text)).count());
    run(&mut || fast_grapheme_segmenter::graphemes(black_box(text)).count());
    run(&mut || finl_unicode::grapheme_clusters::Graphemes::new(black_box(text)).count());
    run(&mut || icu.segment_str(black_box(text)).count() - 1);
    run(&mut || black_box(text).as_bytes().graphemes().count());
    run(&mut || black_box(text).graphemes(true).count());
    let names = ["zwj", "xutf", "fastgs", "finl", "icu4x", "bstr", "useg"];
    let diff: Vec<String> = res.iter().zip(names).filter(|((_, n), _)| *n != res[0].1).map(|((_, n), nm)| format!("{nm} {n}")).collect();
    let rest: Vec<String> = res[1..].iter().map(|(g, _)| format!("{g:>6.2}")).collect();
    println!("{name:>6} | {:>6.2} | {} | {} (zwj {})", res[0].0, rest.join(" "), diff.join(", "), res[0].1);
}

/// The kernel is of x86_64, and there is nothing here to time without it.
#[cfg(not(target_arch = "x86_64"))]
fn main() {
    eprintln!("the kernel this times is of x86_64");
}
