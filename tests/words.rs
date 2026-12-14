//! The words against the rules of UAX #29 read one code point at a time, and against the test file of
//! the UCD.

use zwj::ucd::{WBS, word_classes, word_table_bytes};

fn id(name: &str) -> u8 { WBS.iter().position(|x| *x == name).unwrap() as u8 }

/// The rules as a machine: what is kept after a code point is the two last that count, whether the very
/// last is a ZWJ or a space, and whether a run of regional indicators is half way through a pair.
struct Machine { class: Vec<u8> }

#[derive(Clone, Copy)]
struct State { p: Option<u8>, q: Option<u8>, zwj: bool, wseg: bool, odd: bool }

impl Machine {
    fn new() -> Machine { Machine { class: word_classes() } }
    fn is(&self, c: Option<u8>, names: &[&str]) -> bool { c.is_some_and(|c| names.contains(&WBS[c as usize])) }
    fn letter(&self, c: Option<u8>) -> bool { self.is(c, &["ALetter", "Hebrew_Letter", "ALetter pictograph"]) }
    fn nl(&self, c: Option<u8>) -> bool { self.is(c, &["CR", "LF", "Newline"]) }
    fn over(&self, c: u8) -> bool { self.is(Some(c), &["Extend", "Format", "ZWJ"]) }

    /// The boundary before `x`: 0 none, 1 one, and none where the next that counts is 2 a letter, 3 a
    /// Hebrew letter, 4 a digit.
    fn boundary(&self, s: State, x: u8) -> u8 {
        let x = Some(x);
        let Some(_) = s.p else { return 1 };
        if self.is(s.p, &["CR"]) && self.is(x, &["LF"]) { return 0; }
        if self.nl(s.p) || self.nl(x) { return 1; }
        if s.zwj && self.is(x, &["Other pictograph", "ALetter pictograph"]) { return 0; }
        if s.wseg && self.is(x, &["WSegSpace"]) { return 0; }
        if self.over(x.unwrap()) { return 0; }
        let (hebrew, digit) = (["Hebrew_Letter"], ["Numeric"]);
        let mid_letter = ["MidLetter", "MidNumLet", "Single_Quote"];
        let mid_num = ["MidNum", "MidNumLet", "Single_Quote"];
        if self.letter(s.p) && self.letter(x) { return 0; }
        if self.is(s.p, &hebrew) && self.is(x, &["Single_Quote"]) { return 0; }
        if self.letter(s.p) && self.is(x, &mid_letter) { return 2; }
        if self.is(s.p, &hebrew) && self.is(x, &["Double_Quote"]) { return 3; }
        if self.letter(s.q) && self.is(s.p, &mid_letter) && self.letter(x) { return 0; }
        if self.is(s.q, &hebrew) && self.is(s.p, &["Double_Quote"]) && self.is(x, &hebrew) { return 0; }
        if (self.letter(s.p) || self.is(s.p, &digit)) && self.is(x, &digit) { return 0; }
        if self.is(s.p, &digit) && self.letter(x) { return 0; }
        if self.is(s.q, &digit) && self.is(s.p, &mid_num) && self.is(x, &digit) { return 0; }
        if self.is(s.p, &digit) && self.is(x, &mid_num) { return 4; }
        let katakana = ["Katakana"];
        if self.is(s.p, &katakana) && self.is(x, &katakana) { return 0; }
        let joined = |c| self.letter(c) || self.is(c, &["Numeric", "Katakana"]);
        if (joined(s.p) || self.is(s.p, &["ExtendNumLet"])) && self.is(x, &["ExtendNumLet"]) { return 0; }
        if self.is(s.p, &["ExtendNumLet"]) && joined(x) { return 0; }
        if self.is(s.p, &["Regional_Indicator"]) && s.odd && self.is(x, &["Regional_Indicator"]) { return 0; }
        1
    }

    /// Where the words of a text start, in bytes.
    fn starts(&self, text: &str) -> Vec<usize> {
        let mut s = State { p: None, q: None, zwj: false, wseg: false, odd: false };
        let (mut out, mut wait): (Vec<(usize, bool)>, Option<(usize, u8)>) = (Vec::new(), None);
        for (at, ch) in text.char_indices() {
            let x = self.class[ch as usize];
            let b = self.boundary(s, x);
            let passed = self.over(x) && s.p.is_some() && !self.nl(s.p);
            if !passed {
                if let Some((k, kind)) = wait.take() {
                    out[k].1 = !match kind { 2 => self.letter(Some(x)), 3 => self.is(Some(x), &["Hebrew_Letter"]), _ => self.is(Some(x), &["Numeric"]) };
                }
            }
            if b >= 2 { wait = Some((out.len(), b)); }
            out.push((at, b != 0));
            let (zwj, ri) = (x == id("ZWJ"), x == id("Regional_Indicator"));
            s = if passed { State { zwj, wseg: false, ..s } } else {
                State { p: Some(x), q: if self.nl(s.p) { None } else { s.p }, zwj, wseg: x == id("WSegSpace"), odd: ri && !(self.is(s.p, &["Regional_Indicator"]) && s.odd) }
            };
        }
        out.into_iter().filter(|x| x.1).map(|x| x.0).collect()
    }

    /// The pieces of a text that are words: those that start with what a word is made of.
    fn tokens<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let starts = self.starts(text);
        let like = ["ALetter", "Hebrew_Letter", "ALetter pictograph", "Numeric", "Katakana", "ExtendNumLet", "Other_Letter"];
        let piece = |k: usize| &text[starts[k]..starts.get(k + 1).copied().unwrap_or(text.len())];
        (0..starts.len()).map(piece).filter(|p| self.is(p.chars().next().map(|c| self.class[c as usize]), &like)).collect()
    }
}

#[test]
fn the_table_in_the_source_is_the_table_of_the_ucd() {
    assert!(zwj::classify::WORDS == word_table_bytes(&word_classes()), "src/words.bin is stale: cargo run --release --example tables");
    assert!(std::fs::read_to_string("ucd/WordBreakProperty.txt").unwrap().starts_with(&format!("# WordBreakProperty-{}.{}.{}", zwj::UNICODE_VERSION.0, zwj::UNICODE_VERSION.1, zwj::UNICODE_VERSION.2)));
}

#[test]
fn the_test_file_of_the_ucd() {
    let m = Machine::new();
    let mut lines = 0;
    for line in std::fs::read_to_string("ucd/WordBreakTest.txt").unwrap().lines() {
        let l = line.split('#').next().unwrap().trim();
        if l.is_empty() { continue; }
        let toks: Vec<&str> = l.split_whitespace().collect();
        let (mut text, mut want) = (String::new(), Vec::new());
        for pair in toks.chunks(2).filter(|p| p.len() == 2) {
            if pair[0] == "÷" { want.push(text.len()); }
            text.push(char::from_u32(u32::from_str_radix(pair[1], 16).unwrap()).unwrap());
        }
        assert_eq!(m.starts(&text), want, "the machine: {l}");
        assert_eq!(zwj::words(&text).offsets().collect::<Vec<_>>(), want, "{l}");
        for level in hakmem::isa::available() {
            assert_eq!(zwj::words_lanes(level, &text).offsets().collect::<Vec<_>>(), want, "the lanes of {level:?}: {l}");
        }
        lines += 1;
    }
    assert!(lines > 1000);
}

/// Code points of every class, and of every length in bytes a class has.
const POOL: &[char] = &[
    'a', 'Z', 'é', 'क', '\u{10400}', 'א', 'ב', '1', '7', '\u{661}', 'ア', 'ヵ', '_', '\u{202F}', '\'', '"', '.', '\u{2019}', ':', '\u{B7}', ',', ';', '\u{66C}',
    ' ', ' ', '\u{2003}', '\r', '\n', '\u{85}', '\u{2028}', '\u{B}', '\u{301}', '\u{20DD}', '\u{1F3FB}', '\u{200D}', '\u{AD}', '\u{2060}', '\u{1F1E6}', '\u{1F1FF}',
    '!', '中', '\u{1F600}', '\u{A9}', '\u{2139}', 'あ', '\u{E33}',
    // Hangul under its four leads, one of them shared with Yi, and a letter beside the kana.
    '가', '한', '힣', '둘', '서', '\u{A000}', '\u{31F0}',
];

#[test]
fn texts_by_chance_have_the_words_of_the_machine() {
    let m = Machine::new();
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |n: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 33) as usize % n };
    for round in 0..60_000 {
        // Few classes in a text, so that runs and pairs come about; and lengths around a chunk and two.
        let few: Vec<char> = (0..2 + next(6)).map(|_| POOL[next(POOL.len())]).collect();
        let len = if round % 3 == 0 { next(8) } else { next(200) };
        let text: String = (0..len).map(|_| few[next(few.len())]).collect();
        assert_eq!(zwj::words(&text).offsets().collect::<Vec<_>>(), m.starts(&text), "{text:?}");
        for level in hakmem::isa::available() {
            assert_eq!(zwj::words_lanes(level, &text).offsets().collect::<Vec<_>>(), m.starts(&text), "the lanes of {level:?}: {text:?}");
            assert_eq!(zwj::words_lanes(level, &text).tokens().collect::<Vec<_>>(), m.tokens(&text), "the lanes of {level:?}: {text:?}");
        }
        assert_eq!(zwj::words(&text).tokens().collect::<Vec<_>>(), m.tokens(&text), "{text:?}");
    }
}

#[test]
fn the_corpus_has_the_words_of_the_machine() {
    let m = Machine::new();
    for f in std::fs::read_dir("corpus").into_iter().flatten().map(|e| e.unwrap().path()) {
        let text = std::fs::read_to_string(&f).unwrap();
        let text = &text[..text.floor_char_boundary(200_000)];
        let want = m.starts(text);
        for got in std::iter::once(zwj::words(text)).chain(hakmem::isa::available().map(|level| zwj::words_lanes(level, text))) {
            assert!(got.tokens().eq(m.tokens(text)), "{}: the pieces that are words", f.display());
            let got = got.offsets().collect::<Vec<_>>();
            if let Some(k) = (0..got.len().max(want.len())).find(|&k| got.get(k) != want.get(k)) {
                let at = *got.get(k).or(want.get(k)).unwrap();
                panic!("{}: word {k} at byte {at}: {:?}", f.display(), &text[text.floor_char_boundary(at.saturating_sub(12))..text.ceil_char_boundary((at + 12).min(text.len()))]);
            }
        }
    }
}

#[test]
fn a_room_used_again_has_the_words_of_a_new_one() {
    let texts = ["Don't pay 3.50, o\u{308}k?", "", "🇨🇿🇨🇿 a\u{301}b", "x", &"שלום ע\"ש 1,5 ".repeat(40), "カタカナ_ひらがな 漢字", "\r\n\r\n", &"a b".repeat(100)];
    let mut room = zwj::Room::new();
    // Longer and shorter by turns, so that the room holds what a text before left in it.
    for text in texts.iter().chain(texts.iter().rev()) {
        let (words, want) = (room.words(text), zwj::words(text));
        assert_eq!((words.bits(), words.word_bits()), (want.bits(), want.word_bits()), "{text:?}");
        assert!(words.tokens().eq(want.tokens()), "{text:?}");
        room = words.into_room();
    }
}

/// The pieces of the whole text that hold a byte of the range, and where the first starts.
fn held(text: &str, range: std::ops::Range<usize>) -> (usize, Vec<usize>) {
    let all = zwj::words(text);
    let starts: Vec<usize> = all.offsets().chain([text.len()]).collect();
    let pieces: Vec<(usize, usize)> = starts.windows(2).map(|w| (w[0], w[1])).filter(|&(a, b)| a < range.end && b > range.start || range.is_empty() && a < range.start && b > range.start).collect();
    let start = pieces.first().map_or(if range.is_empty() { all.floor(range.start) } else { range.start }, |p| p.0);
    (start, pieces.iter().map(|p| p.0 - start).collect())
}

#[test]
fn the_words_of_a_part_are_the_words_of_the_whole() {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move |n: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 33) as usize % n };
    for round in 0..40_000 {
        // Spaces and line feeds among the few, and some rounds neither: the part is then read from the start.
        let mut few: Vec<char> = (0..2 + next(5)).map(|_| POOL[next(POOL.len())]).collect();
        if round % 4 != 0 { few.extend([' ', 'a', '\n', ' ', '1'].iter().take(1 + next(5))); }
        let text: String = (0..next(if round % 2 == 0 { 40 } else { 400 })).map(|_| few[next(few.len())]).collect();
        let (a, b) = (next(text.len() + 1), next(text.len() + 1));
        let range = a.min(b)..if round % 7 == 0 { a.min(b) } else { a.max(b) };
        let (start, words) = zwj::words_in(&text, range.clone());
        let (want_start, want) = held(&text, range.clone());
        assert_eq!((start, words.offsets().collect::<Vec<_>>()), (want_start, want), "{text:?} {range:?}");
        let all = zwj::words(&text);
        assert!(all.token_ranges().map(|r| &text[r]).eq(all.tokens()), "{text:?}");
    }
    for f in std::fs::read_dir("corpus").into_iter().flatten().map(|e| e.unwrap().path()) {
        let text = std::fs::read_to_string(&f).unwrap();
        let text = &text[..text.floor_char_boundary(60_000)];
        for _ in 0..300 {
            let a = next(text.len() + 1);
            let range = a..(a + next(300)).min(text.len());
            let (start, words) = zwj::words_in(text, range.clone());
            assert_eq!((start, words.offsets().collect::<Vec<_>>()), held(text, range.clone()), "{} {range:?}", f.display());
        }
    }
}
