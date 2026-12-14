//! Where a line may wrap, against the rules of UAX #14 as they are written and against the test file of
//! the UCD. Needs `ucd/` (run `./fetch-ucd.sh`); the test of the corpus passes on an empty `corpus/`.

use zwj::uax14::{NAMES, Sym, breaks, kinds, syms, table_bytes};

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 33) as usize % n
    }
}

/// The first place where a way differs from the rules, as a count of code points.
fn differs(all: &[Sym], text: &str) -> Option<(usize, &'static str)> {
    let of: Vec<Sym> = text.chars().map(|c| all[c as usize]).collect();
    let want = breaks(&of);
    let (fast, slow) = (zwj::wraps(text), zwj::wraps_portable(text));
    // The kernel over byte lanes, at every level the machine has: where no register is as wide as the level
    // asks, the lanes are words, and a megabyte is long that way.
    for level in hakmem::isa::available() {
        if matches!(level, hakmem::isa::Level::Portable(_)) && text.len() > 50_000 { continue; }
        if zwj::wraps_lanes(level, text).bits() != slow.bits() { return Some((0, "the lanes")); }
    }
    for (n, (at, _)) in text.char_indices().enumerate().skip(1) {
        if slow.is_boundary(at) != (want[n] == 1) { return Some((n, "the table")); }
        if fast.is_boundary(at) != (want[n] == 1) { return Some((n, "the kernel")); }
        // A line has to break after a line end, and nowhere else.
        if fast.is_mandatory(at) != matches!(NAMES[of[n - 1].c as usize], "BK" | "CR" | "LF" | "NL") && !(NAMES[of[n - 1].c as usize] == "CR" && NAMES[of[n].c as usize] == "LF") { return Some((n, "what is mandatory")); }
    }
    None
}

#[test]
fn the_tables_are_of_the_files() {
    assert!(zwj::classify::WRAPS == table_bytes(&syms()).0, "src/wraps.bin is stale: cargo run --release --example tables");
}

#[test]
fn the_test_file_breaks_as_it_says() {
    let all = syms();
    let file = std::fs::read_to_string("ucd/LineBreakTest.txt").unwrap();
    let mut lines = 0;
    for line in file.lines() {
        let body = line.split('#').next().unwrap().trim();
        if body.is_empty() { continue; }
        let (mut want, mut points) = (Vec::new(), Vec::new());
        for tok in body.split_whitespace() {
            match tok { "÷" => want.push(true), "×" => want.push(false), hex => points.push(u32::from_str_radix(hex, 16).unwrap()) }
        }
        // The rules as they are written take a surrogate, which no text has.
        let of: Vec<Sym> = points.iter().map(|&c| all[c as usize]).collect();
        let got = breaks(&of);
        assert!((1..points.len()).all(|i| (got[i] == 1) == want[i]), "the rules: {line}");
        let Some(text) = points.iter().map(|&c| char::from_u32(c)).collect::<Option<String>>() else { continue };
        // The line alone, by the table; and after a text long enough for the kernel, which a line end
        // stands between: after one the rules remember nothing.
        for before in ["", &"The quick (brown) fox, 3.50 a-b.\n".repeat(40)] {
            let whole = format!("{before}{text}");
            for (way, wraps) in [("the kernel", zwj::wraps(&whole)), ("the table", zwj::wraps_portable(&whole))] {
                for (n, (at, _)) in text.char_indices().enumerate().skip(1) {
                    assert!(wraps.is_boundary(before.len() + at) == want[n], "{way}, code point {n}: {line}");
                }
            }
        }
        // The lanes take whole chunks: the line after a long text, at a place of a chunk that goes around
        // with the lines; and at every place for the widest level.
        let levels: Vec<_> = hakmem::isa::available().collect();
        let long = "The quick (brown) fox, 3.50 a-b.\n".repeat(40);
        for (i, &level) in levels.iter().enumerate() {
            let skips = if i + 1 == levels.len() { 0..64 } else { lines % 64..lines % 64 + 1 };
            for skip in skips {
                let whole = format!("{}{text} and then some more of a text, (so) that the lanes take it: 1,5.", &long[skip..]);
                assert!(zwj::wraps_lanes(level, &whole).bits() == zwj::wraps_portable(&whole).bits(), "the lanes of {level:?}, {skip} bytes off: {line}");
            }
        }
        lines += 1;
    }
    assert!(lines > 19000);
}

#[test]
fn texts_by_chance_break_as_the_rules_say() {
    let all = syms();
    let (kind, list) = kinds(&all);
    // A few code points of every kind, of every length in bytes a kind has.
    let mut pool: Vec<Vec<char>> = vec![Vec::new(); list.len()];
    for c in (0..0x110000u32).filter_map(char::from_u32) {
        let p = &mut pool[kind[c as usize] as usize];
        if p.len() < 6 || p.len() < 9 && p.iter().all(|x| x.len_utf8() != c.len_utf8()) { p.push(c); }
    }
    let common: Vec<char> = "abc de 12 ,. () - \n".chars().collect();
    // What the long rules are of, for texts that are mostly of that.
    let heavy: Vec<char> = "a 1,.;:/ ()[]\"'-%$\u{ab}\u{bb}\u{201c}\u{201d}\u{2018}\u{2019}\u{2014}\u{a0}\u{3001}\u{300c}\u{300d}\u{4e00}\u{3042}\u{e01}\u{5d0}\u{301}".chars().collect();
    let mut r = Rng(0x2545_F491_4F6C_DD1D);
    let rounds = 30_000;
    for round in 0..rounds {
        let rare = [2, 4, 8, 40, 400][round % 5];
        // Most of a few chunks, and some of more than the kernel takes in one turn.
        let len = if round % 50 == 0 { 2000 + r.below(4000) } else { 1 + r.below(400) };
        let text: String = (0..len).map(|_| {
            if r.below(rare) == 0 { let p = &pool[r.below(pool.len())]; p[r.below(p.len())] }
            else if round % 3 == 0 { heavy[r.below(heavy.len())] }
            else { common[r.below(common.len())] }
        }).collect();
        if let Some((n, way)) = differs(&all, &text) {
            let from = n.saturating_sub(8);
            panic!("{way} differs at code point {n} of round {round}: ... {}", text.chars().skip(from).take(12).map(|c| zwj::uax14::name(all[c as usize])).collect::<Vec<_>>().join(" "));
        }
    }
}

#[test]
fn the_corpus_breaks_as_the_rules_say() {
    let all = syms();
    for f in std::fs::read_dir("corpus").into_iter().flatten().map(|e| e.unwrap().path()) {
        let text = std::fs::read_to_string(&f).unwrap();
        let text = &text[..text.floor_char_boundary(1 << 20)];
        if let Some((n, way)) = differs(&all, text) { panic!("{}: {way} differs at code point {n}", f.display()); }
        // And from every place a chunk can start at: the kernel's chunks fall elsewhere on the text.
        for skip in 1..9 {
            let part = &text[text.ceil_char_boundary(skip)..text.floor_char_boundary(40_000)];
            assert!(zwj::wraps(part).bits() == zwj::wraps_portable(part).bits(), "{} from byte {skip}", f.display());
            for level in hakmem::isa::available() {
                assert!(zwj::wraps_lanes(level, part).bits() == zwj::wraps_portable(part).bits(), "{}, the lanes of {level:?} from byte {skip}", f.display());
            }
        }
    }
}

/// The kernel takes a chunk at a time and the rules do not: what one chunk ends with, the next must know of.
/// Here it is spaces, which the kernel keeps one of where they come in a row.
#[test]
fn a_seam_between_chunks_does_not_show() {
    let set = b"a1 \t\n\"'()[],.:;!?-/%$";
    let mut text = vec![b'x'; 256];
    for &a in set {
        for &b in set {
            for &c in set {
                for spaces in 0..4 {
                    (text[61], text[62], text[63]) = (a, if spaces & 1 != 0 { b' ' } else { b }, b' ');
                    (text[64], text[65], text[66]) = (if spaces & 2 != 0 { b' ' } else { c }, c, b);
                    let text = std::str::from_utf8(&text).unwrap();
                    assert!(zwj::wraps(text).bits() == zwj::wraps_portable(text).bits(), "{:?}", &text[58..70]);
                    for level in hakmem::isa::available() {
                        assert!(zwj::wraps_lanes(level, text).bits() == zwj::wraps_portable(text).bits(), "the lanes of {level:?}: {:?}", &text[58..70]);
                    }
                }
            }
        }
    }
}

/// A code point that lies across two chunks is the table's, and the lanes take the second chunk from the
/// byte after it: what is under that byte is of no kind the gates are made for, and nothing of it may show.
/// Every kind across the seam, spaces or none after it, and every kind after those.
#[test]
fn a_chunk_taken_over_in_the_middle_breaks_as_the_table_says() {
    let all = syms();
    let (kind, list) = kinds(&all);
    // Of every kind a code point of each length in bytes it has.
    let mut pool: Vec<Vec<char>> = vec![Vec::new(); list.len()];
    for c in (0..0x110000u32).filter_map(char::from_u32) {
        let p = &mut pool[kind[c as usize] as usize];
        if p.iter().all(|x| x.len_utf8() != c.len_utf8()) { p.push(c); }
    }
    let levels: Vec<_> = hakmem::isa::available().collect();
    let mut text = String::new();
    for &across in pool.iter().flatten().filter(|c| c.len_utf8() > 1) {
        for &after in pool.iter().map(|p| &p[0]) {
            for lead in 1..across.len_utf8() {
                for spaces in 0..3 {
                    text.clear();
                    text.extend(std::iter::repeat_n('x', 128 - lead));
                    text.push(across);
                    text.extend(std::iter::repeat_n(' ', spaces));
                    text.push(after);
                    text.push_str(" and the rest of a text, as long as the lanes ask of one: two chunks, and a little more than that.");
                    for &level in &levels {
                        assert!(zwj::wraps_lanes(level, &text).bits() == zwj::wraps_portable(&text).bits(), "the lanes of {level:?}: {:?}, {spaces} spaces, {:?}", across, after);
                    }
                }
            }
        }
    }
}

#[test]
fn the_pieces_are_what_a_line_is_filled_with() {
    let wraps = zwj::wraps("Is it $3.50 (or so)? Well-known.\nYes");
    assert!(wraps.iter().eq(["Is ", "it ", "$3.50 ", "(or ", "so)? ", "Well-", "known.\n", "Yes"]));
    assert_eq!(wraps.offsets().filter(|&at| wraps.is_mandatory(at)).collect::<Vec<_>>(), [33]);
    assert_eq!(zwj::wraps("").len(), 0);
    let crlf = zwj::wraps("a\r\nb\rc\u{2028}d\u{85}e");
    assert!(crlf.iter().eq(["a\r\n", "b\r", "c\u{2028}", "d\u{85}", "e"]));
    assert!(crlf.offsets().skip(1).all(|at| crlf.is_mandatory(at)) && !crlf.is_mandatory(2) && !crlf.is_mandatory(0));
}
