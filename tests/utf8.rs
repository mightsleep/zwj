//! The bytes that are UTF-8, against the standard library.

use zwj::utf8::{Lengths, lengths, text, valid};

fn check(b: &[u8]) {
    let want = std::str::from_utf8(b).ok();
    assert_eq!(valid(b), want.is_some(), "{b:02X?}");
    assert_eq!(lengths(b), want.map(|s| Lengths { chars: s.chars().count(), utf16: s.encode_utf16().count() }), "{b:02X?}");
}

/// Every pair of first bytes with the edges of every range after them: at the start of a chunk, over its end
/// and at the end of a text of every length around a chunk's, and cut short after each byte.
#[test]
fn every_pair_with_the_edges_after_it() {
    let edges = [0x00u8, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC2, 0xE0, 0xED, 0xF0, 0xF4, 0xF5, 0xFF];
    for pad in [0usize, 60, 61, 62, 63, 64, 65] {
        let mut v = vec![b'a'; pad + 4 + 70];
        for a in 0..=255u8 {
            for c in 0..=255u8 {
                for &d in &edges {
                    for &e in &edges {
                        v[pad..pad + 4].copy_from_slice(&[a, c, d, e]);
                        check(&v);
                        for len in pad + 1..=pad + 4 { check(&v[..len]); }
                    }
                }
            }
        }
    }
}

/// The corpus, and parts of it with a byte changed, dropped or put in.
#[test]
fn corpus_with_bytes_changed() {
    let mut x = 0x9E3779B97F4A7C15u64;
    let mut rnd = move |m: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % m as u64) as usize };
    let mut files = 0;
    for f in std::fs::read_dir("corpus").unwrap() {
        let src = std::fs::read(f.unwrap().path()).unwrap();
        assert_eq!(text(&src), std::str::from_utf8(&src).ok());
        for _ in 0..20_000 {
            let from = rnd(src.len() - 300);
            let mut t = src[from..from + 1 + rnd(299)].to_vec();
            for _ in 0..rnd(3) {
                let i = rnd(t.len());
                match rnd(3) { 0 => t[i] = rnd(256) as u8, 1 => { t.remove(i); } _ => t.insert(i, rnd(256) as u8) }
                if t.is_empty() { t.push(0); }
            }
            check(&t);
        }
        files += 1;
    }
    assert!(files > 0);
}

#[test]
fn nothing_and_little() {
    for b in [&b""[..], b"a", b"\xC3", b"\xC3\xA9", b"\x80", b"\xF0\x9F\x87\xA8", b"\xF0\x9F\x87", b"\xED\xA0\x80", b"\xC0\x80", b"\xF4\x90\x80\x80"] { check(b); }
    assert_eq!(text(b"\xC3\xA9"), Some("é"));
    assert_eq!(text(b"\xC3"), None);
    assert_eq!(lengths("e\u{301}🇨🇿!".as_bytes()), Some(Lengths { chars: 5, utf16: 7 }));
    assert_eq!(lengths(b""), Some(Lengths { chars: 0, utf16: 0 }));
}
