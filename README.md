# zwj

Where one character ends and the next begins (UAX #29 grapheme
clusters), found at the speed of memory in every script, not only in
ASCII. Named after the code point that makes the question hard.

```rust
let clusters = zwj::clusters("e\u{301}🇨🇿!");
assert_eq!(clusters.len(), 3);
assert_eq!(clusters.get(1), Some("🇨🇿"));
```

It runs on any machine and gives the same answers on each. With AVX-512
(VBMI and BITALG) and BMI2 a kernel passes the text 64 bytes a step;
without them the rules go as a table, eight bytes a step where the text
lets them. Not released yet: see what is missing, at the end.

## The method

What follows is the kernel.

One pass over the bytes. No code point is decoded and no class is
written down. The output is a bitmap over the bytes with a bit at every
cluster start.

**The filter.** Most chunks of 64 bytes hold nothing the rules would
look at: no mark, no joiner, no flag, no jamo. A code point is a key,
its lead byte and for a lead of three or four bytes the byte after. A
perfect hash gives the key one of 128 slots, and a slot says one
interval of the next byte. A chunk with no code point inside its
interval has its boundaries at the starts of its code points, less the
LF of a CR LF. The filter is exact for every script and keeps no state.

**The blocks.** Where the filter fails, the slot names a block of 64
code points, a byte of properties each. The two blocks last seen are
kept in registers, a bit a code point a property, and a chunk asks a
property of all its code points with one bit shuffle. A third block in
one chunk, an emoji, or a property the lean path does not know sends
the chunk to a slower path that knows everything.

**The rules.** They are closed forms over the masks of a chunk:

- A mark takes its own boundary away.
- An Indic conjunct is an addition: a carry started at a linker runs
  through the marks after it and lands on the consonant.
- Regional indicators go by twos, which is the parity of a run.
- A pictograph after a ZWJ is another addition, through the modifiers
  before the joiner.
- A control keeps the boundary of a mark after it. A Prepend takes the
  boundary after it, by a shift over code points.
- Hangul is told by its bytes. A syllable has three phases, and a class
  starts at one and ends at one: L 0 to 0, V 1 to 1, T 2 to 2, LV 0 to
  1, LVT 0 to 2. Two neighbours are one cluster where the right one
  starts at the phase the left one ends at, or the next. All of Hangul
  but five vowels is three bytes, so the neighbour on the left is three
  bytes back. And LV from LVT is a sum of bytes: a syllable is LV where
  its number is a multiple of 28, and 4096 and 64 are both 8 modulo 28.

What a chunk hands to the next is a few bits: an open conjunct, the
parity of the flags, whether it ended in a control, a Prepend or a
jamo.

## Without the kernel

On a machine the kernel cannot run on, the rules are a table: a state
and a class give the next state and whether a cluster starts. A code
point a step, which is what every segmenter does, and it is not what
most of a text needs.

**Soft code points.** Most code points are calm: after one the machine
is in one state whatever came before, and a cluster starts at it. A
mark sticks to what is before it. A consonant starts a cluster unless a
linker reaches it. A run of these needs no machine, only the kind of
each, and the machine is asked which classes that is true of: every
pair of classes in every state, when the tables are made. A class the
answer is wrong after is not soft. A control is such.

**The kind of a code point from its bytes.** One read of a table, by a
trick of chess programs. Eight bytes from the start of a code point are
a word; the bits that do not tell its kind are set, the word is
multiplied by a number that goes with the lead byte, and the top 16
bits of the product are where the kind is. These are the black magic
bitboards of Volker Annuss, with a lead byte for a square and the bytes
after it for the pieces in the way. For the leads of three and four
bytes the numbers are made and not searched for: two bits of the number
bring the bytes after the lead together, and seven at the top move the
lead's own block to its place in the table. The table is 64 KiB for all
of Unicode.

**Eight bytes a step.** The kinds of eight bytes are a word, a byte
each. Where a cluster starts is the kernel's sum in that word: a byte
that lets a linker through is all ones, so a carry started at a linker
runs through the marks after it and into the consonant, across bytes
and from one word to the next. One multiplication gathers a bit from
every byte into the bitmap.

**A word that stops.** A byte that is not soft stops the run. As the
A/B bitboards of Bitfoot take a ray up to its first blocker, the word
is taken up to the first such byte, by `x & -x` and one subtraction,
and the machine goes on from there until the text is calm again.

**ASCII.** Sixteen bytes a step with two tests of a word and one write
to the bitmap; and after sixteen, 64 a step by whatever vectors the
machine has, through hakmem, up to the first byte that is not ASCII.
Every byte of such a run starts a cluster unless it is a CR or follows
one, so one compare a block is all that is asked.

**The kernel's filter.** The filter of the kernel is four small
tables, and a machine without the kernel can ask them too: NEON looks
a byte up in 64 with one instruction, and AVX2 in sixteen, so that a
table is four lookups or eight. Sixteen bytes a step with NEON and
thirty-two with AVX2: where no code point of them is one the rules look
at, a cluster starts at every code point, and the machine and the words
are not asked. A text the filter stops is asked less and less often,
and pays one compare a step. With AVX2 Russian, Korean and Japanese go
three times as fast as by the words, Chinese nearly so, Arabic twice;
Hindi, Tamil and Thai as before. With NEON the tests pass under qemu
and nothing has been timed.

GB/s on the same machine and texts as below, for `clusters` and a count
of them, by the table alone, without the filter, and with the vectors
of the ASCII runs held to AVX2:

| text | by the table | unicode-segmentation |
|---|---|---|
| English | 25.5 | 1.06 |
| Chinese | 2.3 | 0.51 |
| emoji test | 3.5 | 0.73 |
| Thai | 2.3 | 0.37 |
| Arabic | 2.0 | 0.36 |
| Tamil | 1.9 | 0.28 |
| Russian | 1.6 | 0.31 |
| Hindi | 1.6 | 0.20 |
| Japanese | 1.5 | 0.29 |
| Korean | 1.3 | 0.17 |

## The oracle

The rules of UAX #29 written as a machine of 13 states are the
reference. Its transition monoid has 23 elements and one group, Z2,
the parity of a run of regional indicators, which is why the rules have
closed forms at all.

- `GraphemeBreakTest.txt` of Unicode 18: 853 of 853, by the machine, by
  a formula on bitmasks of classes, and by the kernel.
- Random strings over the classes, formula against machine.
- Every code point in four places of a chunk, kernel against machine.
- Random texts built to cross chunks in the middle of a scan, and
  every pair of the hard classes at every offset in a chunk (controls,
  Prepend, Hangul, joiners, linkers), kernel against machine.
- Ten texts in ten scripts: the same clusters as `unicode-segmentation`
  on every one.
- The table against the kernel, bit for bit, on the texts and on every
  unit of text next to every hard one; and the numbers of the lookup
  against the tables they were made for.
- A fuzzer: any bytes, the kernel from a copy, the kernel where the
  text lies and the way without it, each against
  `unicode-segmentation`, and the UTF-8 pass against the standard
  library.
- A second fuzzer for what is asked of the pieces: clusters, lines
  and code points, each against a list of starts made another way,
  at every byte and for every piece; and the clusters of a part of a
  text against those of the whole.

```sh
cargo nextest run
cargo fuzz run clusters
cargo fuzz run pieces
```

## Numbers

Of the kernel, as the bitmap alone. GB/s on one core of a Ryzen AI 5 340 (Zen 5), `target-cpu=native`,
texts of 100 to 670 kB from Wikipedia and an emoji test file.

A text passed over and over is a text the branch predictor knows by
heart. The first column is zwj on a text it has not seen: the lines of
the corpus in a new order, 16 MiB of it. That is the number to quote.
The other columns are the same text again and again, which is the kinder
measurement.

| text | zwj, new text | zwj | xutf 1.6 | fast-grapheme-segmenter | icu4x | unicode-segmentation |
|---|---|---|---|---|---|---|
| English | 24.6 | 27.5 | 29.1 | 9.5 | 0.24 | 1.19 |
| Chinese | 22.6 | 25.7 | 1.49 | 1.37 | 0.26 | 0.48 |
| Russian | 21.4 | 24.6 | 0.65 | 0.95 | 0.28 | 0.30 |
| Japanese | 20.8 | 23.7 | 0.90 | 0.92 | 0.28 | 0.29 |
| Korean | 20.3 | 23.3 | 0.56 | 1.00 | 0.25 | 0.17 |
| Thai | 12.6 | 15.5 | 1.10 | 1.02 | 0.28 | 0.36 |
| Arabic | 11.2 | 16.4 | 0.83 | 0.98 | 0.27 | 0.35 |
| Tamil | 10.5 | 12.7 | 0.74 | 0.70 | 0.32 | 0.28 |
| Hindi | 8.0 | 8.4 | 0.56 | 0.59 | 0.27 | 0.19 |
| emoji test | 3.6 | 4.5 | 5.4 | 3.8 | 0.25 | 0.76 |

It loses twice. On English `xutf` has a path for ASCII that is a little
shorter. On the emoji test file, where every chunk goes to the slow
path, `xutf` is faster as well.

The scripts fall into two groups. Where marks are rare, nearly every
chunk passes the filter. In Thai, Arabic, Tamil and Hindi a chunk in
every few holds a mark, and the cost is the branch that tells the two
kinds of chunk apart, not the work in either.

## The API

```rust
let clusters = zwj::clusters("e\u{301}🇨🇿!");
assert_eq!(clusters.len(), 3);
assert_eq!(clusters.get(1), Some("🇨🇿"));
assert_eq!(clusters.prefix(2), "e\u{301}🇨🇿");
assert_eq!(clusters.next(0), Some(3));
assert!(clusters.iter().rev().eq(["!", "🇨🇿", "e\u{301}"]));
assert_eq!(clusters.prefix_bytes(10), "e\u{301}");     // what fits in ten bytes
assert_eq!(clusters.step(0, 2), 11);                  // a cursor two clusters on
assert_eq!(clusters.indices().nth(1), Some((3, "🇨🇿")));

let lines = zwj::lines("one\r\ntwo\nthree");
assert_eq!((lines.len(), lines.get(1)), (3, Some("two\n")));

// Where a cursor is, as an editor says it: the line, and the clusters of the line before it.
let (text, cursor) = ("one\ne\u{301}🇨🇿!", 15);
let (lines, clusters) = (zwj::lines(text), zwj::clusters(text));
assert_eq!((lines.index(cursor), clusters.count_in(lines.floor(cursor)..cursor)), (1, 2));

let chars = zwj::chars("naïve 🇨🇿");
assert_eq!((chars.len(), chars.get(2)), (8, Some("ï")));
let units = zwj::utf16("a🇨🇿b");
assert_eq!((units.at(9), units.byte(5)), (5, Some(9)));

assert!(zwj::utf8::valid("🇨🇿".as_bytes()));
```

`Pieces` is a text cut by a bitmap, with rank and select over it:
counting, the nth piece, the piece at a byte, the boundary before or
after one or many, a prefix or a suffix of so many pieces, the most
pieces that fit in so many bytes, iteration from either end with the
byte each piece starts at. None
of these reads the text again, and the directory is made by the first
of them that needs it: counting and iterating do not. `zwj::clusters` keeps one segmenter for
all its calls; `Segmenter::new` makes one to keep yourself, and its
`clusters_in` gives the clusters of a range of a text without passing
the rest. `zwj::lines` cuts a text into lines the same way and
`zwj::chars` into code points, so the n-th of either is found without a
walk from the start; `zwj::utf16` turns an offset in bytes into one in
units of UTF-16 and back, which is what an editor's protocol asks.
`zwj::utf8` says whether bytes are a text and how long it is in code
points and in units of UTF-16. `zwj::UNICODE_VERSION` is the Unicode
the tables are of.

## Running it

```sh
nix develop                         # the toolchain, cargo-nextest, cargo-fuzz, and on x86-64 a cross linker and qemu
./fetch-ucd.sh                      # UCD files into ucd/, not kept in the tree
cargo run --release --example tables      # src/tables.bin, which the library is built with
RUSTFLAGS="-C target-cpu=native" cargo run --release --example pipeline -- corpus/*.txt
LIBS=1 RUSTFLAGS="-C target-cpu=native" cargo run --release --example pipeline -- corpus/*.txt
cargo fuzz run clusters           # any bytes, every way the library has against unicode-segmentation
cargo fuzz run pieces             # every question of the pieces, lines and clusters of a part
cargo nextest run --target aarch64-unknown-linux-gnu   # the tests of the other architecture, under qemu
```

`corpus/` is not in the tree either: any UTF-8 text will do. The tests
need `ucd/`, and read `corpus/` if it is there.

## What is missing

A release: the crate depends on a [hakmem](https://github.com/mightsleep/hakmem)
that is not out yet. Streaming with the state carried between calls. A
kernel for NEON and for AVX2: other machines go by the table, with
the kernel's filter asked first. The
kernel written on hakmem rather than on raw intrinsics. On aarch64
the tests pass under qemu, and nothing has been timed there. Word,
sentence and line breaks are the same kind of machine and are not
planned yet.
