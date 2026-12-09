//! UTF-8 bytes to grapheme property classes, written at the last byte of
//! each code point, without decoding: scalar baseline (decode + two-level
//! table) against AVX-512 VBMI (block keys from raw bytes, ASCII by one
//! vpermi2b, all-Other BMP blocks by a 1024-bit bitmap, the rest by a cache
//! of eight 64-byte rows in registers, misses by a scalar fetch).

use std::time::Instant;
use std::{env, fs, hint::black_box};

#[path = "../classify_core.rs"]
mod cc;
use cc::*;

fn main() {
    let t = load();
    let files: Vec<String> = env::args().skip(1).collect();
    println!("{:>8} {:>8} | scalar GB/s | simd GB/s | speedup | slow fetches / KiB", "corpus", "bytes");
    for f in files {
        let text = fs::read_to_string(&f).unwrap();
        let len = text.len();
        let mut buf = vec![0u8; 4];
        buf.extend_from_slice(text.as_bytes());
        buf.extend_from_slice(&[0u8; 128]);
        let mut a = vec![0u8; len];
        let mut b = vec![0u8; buf.len()];
        scalar(&t, &text, &mut a);
        let mut st = Stats::default();
        unsafe { simd(&t, &buf, len, &mut Store(&mut b), &mut st) };
        let mut bad = 0;
        for (i, c) in text.char_indices() { let e = i + c.len_utf8() - 1; if a[e] != b[e] { bad += 1; if bad < 4 { eprintln!("{f}: U+{:04X} at {e}: scalar {} simd {}", c as u32, a[e], b[e]); } } }
        let reps = (200_000_000 / len).max(1);
        let t0 = Instant::now();
        for _ in 0..reps { scalar(&t, black_box(&text), &mut a); black_box(&a); }
        let ts = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let mut st2 = Stats::default();
        for _ in 0..reps { unsafe { simd(&t, black_box(&buf), len, &mut Store(&mut b), &mut st2) }; black_box(&b); }
        let tv = t0.elapsed().as_secs_f64();
        let gb = (len * reps) as f64 / 1e9;
        let name = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().to_string();
        let ch = (len as u64).div_ceil(64);
        eprintln!("{f}: non-ASCII chunks {:.0}%, uniform {:.0}%, slots/chunk {:.2}, level1 {:.0}%, hist {:?}", 100.0 * st.nonascii as f64 / ch as f64, 100.0 * st.uniform as f64 / st.nonascii.max(1) as f64, st.slot_iters as f64 / st.nonascii.max(1) as f64, 100.0 * st.l1 as f64 / st.nonascii.max(1) as f64, &st.hist[..6]);
        println!("{:>8} {:>8} | {:>10.2} | {:>9.2} | {:>6.1}x | {:.2}{}", name, len, gb / ts, gb / tv, ts / tv, st.slow as f64 * 1024.0 / len as f64, if bad > 0 { format!("  MISMATCHES {bad}") } else { String::new() });
    }
}
