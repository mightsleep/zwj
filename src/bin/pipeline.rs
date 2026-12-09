//! Times the pipeline of `zwj::pipeline` pass by pass, checks it against the
//! scalar reference and `unicode-segmentation`, and with `LIBS=1` compares
//! it with every Rust segmenter at hand.
//!
//! A text passed over and over is a text the branch predictor knows by
//! heart, and the numbers of such a run are of a machine that has read the
//! text before: up to twice what it does on one it has not. So next to
//! each there is a line for a new text, the pieces of the corpus in an
//! order they were never in, 16 MiB of it. That one is the number to quote.
use std::time::Instant;
use std::{env, fs, hint::black_box};
use unicode_segmentation::UnicodeSegmentation;
use zwj::classify::*;
use zwj::pipeline::*;

fn bench(reps: usize, mut f: impl FnMut() -> usize) -> (f64, usize) {
    let mut r = 0;
    let t0 = Instant::now();
    for _ in 0..reps { r = black_box(f()); }
    (t0.elapsed().as_secs_f64(), r)
}

/// A text of the corpus's kind that no predictor has seen: its lines, the
/// long ones cut, in a new order for every copy, to 16 MiB.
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
fn best(len: usize, mut f: impl FnMut()) -> f64 {
    (0..5).map(|_| { let t0 = Instant::now(); f(); len as f64 / 1e9 / t0.elapsed().as_secs_f64() }).fold(0.0, f64::max)
}

fn main() {
    let t = load();
    let w = words(&t);
    let q = pass2_tables(&t, &w);
    if std::env::var_os("LIBS").is_some() { return libs(&t, &q); }
    println!("{:>6} {:>7} | GB/s: pipeline (classify only) | xutf | unicode-seg | x xutf | clusters: ours / xutf / useg", "corpus", "bytes");
    for f in env::args().skip(1) {
        let text = fs::read_to_string(&f).unwrap();
        let len = text.len();
        let mut b = bufs(&text);
        let mut st = Stats::default();
        pipeline(&t, &q, &text, &mut b, &mut st);
        let ours: Vec<usize> = b.bounds.iter().enumerate().flat_map(|(c, &x)| (0..64).filter(move |i| x >> i & 1 == 1).map(move |i| 64 * c + i)).collect();
        let refr = reference(&t, &w, &text);
        let useg: Vec<usize> = text.grapheme_indices(true).map(|(i, _)| i).collect();
        let name = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().to_string();
        if ours != refr { println!("{name}: MISMATCH vs reference ({} vs {} clusters)", ours.len(), refr.len()); }
        let reps = (300_000_000 / len).max(3);
        let (tp, np) = bench(reps, || pipeline(&t, &q, black_box(&text), &mut b, &mut st));
        let (tc, _) = bench(reps, || { let mut s = Compress { cps: &mut b.cps, starts: &mut b.starts, n: 0 }; unsafe { simd(&t, &b.buf, len, &mut s, &mut st) }; s.n });
        let n = { let mut s = Compress { cps: &mut b.cps, starts: &mut b.starts, n: 0 }; unsafe { simd(&t, &b.buf, len, &mut s, &mut st) }; s.n };
        let (t2, _) = bench(reps, || { unsafe { pass2(&w, &b.cps, n, &mut b.brk) }; 0 });
        let (t2m, _) = bench(reps, || { unsafe { pass2_masks(&w, &b.cps, n, &mut b.brk) }; 0 });
        eprintln!("{name}: pass2 masks only {:.1} ns / 64 cp", t2m * 1e9 / (reps * n / 64) as f64);
        let mut fast = 0;
        hakmem::dispatch!(|cpu| zwj::masks::breaks(cpu, &q.m, &b.cps, n, &mut b.brk, &mut fast, &mut SOT.clone()));
        let mut chk = vec![0u64; b.brk.len()];
        unsafe { pass2(&w, &b.cps, n, &mut chk) };
        let words = n.div_ceil(64);
        let agree = (0..words).all(|i| { let v = if n - 64 * i >= 64 { !0 } else { (1u64 << (n - 64 * i)) - 1 }; (chk[i] ^ b.brk[i]) & v == 0 });
        let (t2b, _) = bench(reps, || { hakmem::dispatch!(|cpu| zwj::masks::breaks(cpu, &q.m, &b.cps, n, &mut b.brk, &mut fast, &mut SOT.clone())); 0 });
        eprintln!("{name}: pass2b {:.1} ns / 64 cp, agrees with pass2: {agree}, fast words {:.0}%", t2b * 1e9 / (reps * n / 64) as f64, 100.0 * (fast as f64 / (reps + 1) as f64) / words as f64);
        let (t3, _) = bench(reps, || { hakmem::dispatch!(|cpu| zwj::deposit::deposit(cpu, &b.brk, &b.starts, &mut b.bounds)); 0 });
        eprintln!("{name}: ns per 64 cp: pass1 {:.1}  pass2 {:.1}  pass3 {:.1}  (cps {n})", tc * 1e9 / (reps * n / 64) as f64, t2 * 1e9 / (reps * n / 64) as f64, t3 * 1e9 / (reps * n / 64) as f64);
        let three = b.bounds.clone();
        let (_, fast_c, ascii_c) = fused(&t, &q, &text, &mut b, &mut st);
        let same = three == b.bounds;
        let (tf, nf) = bench(reps, || fused(&t, &q, black_box(&text), &mut b, &mut st).0);
        let chunks = len.div_ceil(64) as f64;
        println!("{name:>6}: fused {:.2} GB/s ({:.1}x xutf after), same bounds as 3-pass: {same}, clusters {nf}, chunks ascii {:.0}% fast {:.0}%", (len * reps) as f64 / 1e9 / tf, 0.0, 100.0 * ascii_c as f64 / chunks, 100.0 * fast_c as f64 / chunks);
        let ascii_cls: [u8; 128] = core::array::from_fn(|c| t.rows[t.block_row[c >> 6] as usize][c & 63]);
        let mut cache = unsafe { Cache::new() };
        let mut segs = 0;
        unsafe { segmented(&t, &q, &ascii_cls, &text, &mut b, &mut st, &mut cache, &mut segs, true) };
        let same_s = three == b.bounds;
        let (ts, ns) = bench(reps, || unsafe { segmented(&t, &q, &ascii_cls, black_box(&text), &mut b, &mut st, &mut cache, &mut 0, true) });
        let (t1, _) = bench(reps, || unsafe { segmented(&t, &q, &ascii_cls, black_box(&text), &mut b, &mut st, &mut cache, &mut 0, false) });
        eprintln!("{name}: one segment {:.2} GB/s", (len * reps) as f64 / 1e9 / t1);
        println!("{name:>6}: segmented {:.2} GB/s, same bounds: {same_s}, clusters {ns}, non-ASCII segments {segs}", (len * reps) as f64 / 1e9 / ts);
        let pl = zwj::scout::plain(&t);
        let mut lsegs = 0;
        unsafe { leveled(&t, &q, &pl, &text, &mut b, &mut st, &mut cache, &mut lsegs) };
        let same_l = three == b.bounds;
        let (tl, nl) = bench(reps, || unsafe { leveled(&t, &q, &pl, black_box(&text), &mut b, &mut st, &mut cache, &mut 0) });
        let (tsc, _) = bench(reps, || { unsafe { zwj::scout::scout(&pl, black_box(&b.buf), len, 0, len.div_ceil(64), &mut b.bounds, &mut b.plain) }; 0 });
        let done = b.plain[..len.div_ceil(64).div_ceil(64)].iter().map(|x| x.count_ones() as usize).sum::<usize>();
        println!("{name:>6}: leveled {:.2} GB/s, same bounds: {same_l}, clusters {nl}, stretches {lsegs}, plain chunks {:.0}%, scout alone {:.1} GB/s", (len * reps) as f64 / 1e9 / tl, 100.0 * done as f64 / len.div_ceil(64) as f64, (len * reps) as f64 / 1e9 / tsc);
        {
            let new = new_text(&text);
            let n = new.len();
            let mut nb = bufs(&new);
            let lv = best(n, || { black_box(unsafe { leveled(&t, &q, &pl, black_box(&new), &mut nb, &mut st, &mut cache, &mut 0) }); });
            // Before the scout runs alone: it leaves bits a pass after it would add to.
            let same = unsafe { leveled(&t, &q, &pl, &new, &mut nb, &mut st, &mut cache, &mut 0) } == new.graphemes(true).count();
            let sc = best(n, || unsafe { zwj::scout::scout(&pl, black_box(&nb.buf), n, 0, n.div_ceil(64), &mut nb.bounds, &mut nb.plain) });
            let xu = best(n, || { black_box(xutf::graphemes_str(black_box(&new)).count()); });
            let (kt, resets) = (zwj::kernel::Tables::from_classes(&t), zwj::clusters::resets(&t.names));
            let dr = best(n, || { black_box(unsafe { zwj::pipeline::direct(&t, &q, &kt, &resets, black_box(&new), &mut nb, &mut st, &mut cache, &mut 0) }); });
            let mut dsegs = 0;
            let same_d = unsafe { zwj::pipeline::direct(&t, &q, &kt, &resets, &new, &mut nb, &mut st, &mut cache, &mut dsegs) } == new.graphemes(true).count();
            println!("{name:>6}: on a new text: direct {dr:.2} GB/s, stretches {dsegs}; clusters as unicode-segmentation: {same_d}");
            println!("{name:>6}: on a new text: leveled {lv:.2} GB/s, scout alone {sc:.1} GB/s, xutf {xu:.2} GB/s, {:.1}x; clusters as unicode-segmentation: {same}", lv / xu);
        }
        let (tx, nx) = bench(reps, || xutf::graphemes_str(black_box(&text)).count());
        let (tu, nu) = bench(reps, || black_box(&text).graphemes(true).count());
        let gb = (len * reps) as f64 / 1e9;
        let diff = useg.iter().filter(|o| ours.binary_search(o).is_err()).count() + ours.iter().filter(|o| useg.binary_search(o).is_err()).count();
        println!("{:>6} {:>7} | {:>6.2} ({:>5.2}) | {:>5.2} | {:>5.2} | {:>5.1}x | {} / {} / {} (diff vs useg {})", name, len, gb / tp, gb / tc, gb / tx, gb / tu, tx / tp, np, nx, nu, diff);
    }
}

/// Compact comparison with every Rust segmenter at hand: GB/s and cluster counts.
fn libs(t: &Tables, q: &Pass2) {
    use bstr::ByteSlice;
    let icu = icu_segmenter::GraphemeClusterSegmenter::new();
    let ascii_cls: [u8; 128] = core::array::from_fn(|c| t.rows[t.block_row[c >> 6] as usize][c & 63]);
    println!("{:>6} | {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} | counts differ", "corpus", "ours3", "ourSeg", "xutf", "fastgs", "finl", "icu4x", "bstr", "useg");
    for f in env::args().skip(1) {
        let text = fs::read_to_string(&f).unwrap();
        let len = text.len();
        let mut b = bufs(&text);
        let mut st = Stats::default();
        let mut cache = unsafe { Cache::new() };
        let reps = (200_000_000 / len).max(3);
        let gb = (len * reps) as f64 / 1e9;
        let mut res: Vec<(f64, usize)> = Vec::new();
        let mut run = |f: &mut dyn FnMut() -> usize| { let (s, n) = bench(reps, f); res.push((gb / s, n)); };
        run(&mut || pipeline(t, q, black_box(&text), &mut b, &mut st));
        run(&mut || unsafe { segmented(t, q, &ascii_cls, black_box(&text), &mut b, &mut st, &mut cache, &mut 0, true) });
        run(&mut || xutf::graphemes_str(black_box(&text)).count());
        run(&mut || fast_grapheme_segmenter::graphemes(black_box(&text)).count());
        run(&mut || finl_unicode::grapheme_clusters::Graphemes::new(black_box(&text)).count());
        run(&mut || icu.segment_str(black_box(&text)).count() - 1);
        run(&mut || black_box(&text).as_bytes().graphemes().count());
        run(&mut || black_box(&text).graphemes(true).count());
        let names = ["ours3", "ourSeg", "xutf", "fastgs", "finl", "icu4x", "bstr", "useg"];
        let diff: Vec<String> = res.iter().zip(names).filter(|((_, n), _)| *n != res[0].1).map(|((_, n), nm)| format!("{nm} {n}")).collect();
        let name = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().to_string();
        println!("{:>6} | {:>6.2} {:>6.2} | {} | {} (ours {})", name, res[0].0, res[1].0,
            res[2..].iter().map(|(g, _)| format!("{g:>6.2}")).collect::<Vec<_>>().join(" "), if diff.is_empty() { "-".into() } else { diff.join(", ") }, res[0].1);
    }
}
