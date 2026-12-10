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
(VBMI and BITALG) and BMI2 a kernel passes the text 64 bytes a step.
Without them the rules go as a table, eight bytes a step where the text
lets them, and with AVX2 or NEON the kernel's filter is asked first and
takes most of a text that has few marks. Not released yet: see what is
missing, at the end. Every trick it stands on is listed before that.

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

## Benchmarks

A first cut. One core of a Ryzen AI 5 340 (Zen 5), `target-cpu=native`,
texts of 100 to 670 kB from Wikipedia and an emoji test file. One run
of a notebook whose clock moves: between runs a number moves by a
tenth, and by a quarter when the machine holds itself back. The
columns of a table were taken together. The example `bench` prints
these tables.

Every column counts the clusters of a text. For zwj that is
`clusters(text).len()`, the bitmap made and counted; for the others the
count of their iterator. `zwj` is the kernel. `filter and table` is
what a machine with AVX2 and no AVX-512 does, and `table` what a
machine with neither does, both run here by a segmenter told to go
without the kernel; their runs of ASCII still go by the vectors this
machine has.

A text passed over and over is a text the branch predictor knows by
heart. So first a text nobody has seen: the lines of the file in a new
order, 16 MiB of it. These are the numbers to quote, GB/s:

| text | zwj | zwj, filter and table | zwj, table | xutf | fast-grapheme-segmenter | finl_unicode | bstr | unicode-segmentation | icu4x |
|---|---|---|---|---|---|---|---|---|---|
| English | 22.76 | 17.65 | 16.74 | 12.26 | 6.20 | 0.46 | 0.19 | 1.08 | 0.25 |
| Chinese | 20.84 | 4.77 | 1.80 | 1.25 | 1.38 | 0.55 | 0.11 | 0.45 | 0.27 |
| Russian | 19.59 | 4.09 | 1.44 | 0.60 | 0.87 | 0.48 | 0.08 | 0.29 | 0.29 |
| Japanese | 19.21 | 4.10 | 1.24 | 0.82 | 0.93 | 0.66 | 0.07 | 0.27 | 0.28 |
| Korean | 18.64 | 4.04 | 1.18 | 0.51 | 0.91 | 0.36 | 0.05 | 0.17 | 0.25 |
| Thai | 11.96 | 1.93 | 1.95 | 0.99 | 1.09 | 0.52 | 0.09 | 0.35 | 0.29 |
| Arabic | 10.67 | 2.43 | 1.59 | 0.74 | 0.96 | 0.47 | 0.08 | 0.33 | 0.27 |
| Tamil | 11.05 | 1.66 | 1.68 | 0.69 | 0.78 | 0.54 | 0.08 | 0.27 | 0.32 |
| Hindi | 7.68 | 1.41 | 1.42 | 0.53 | 0.58 | 0.48 | 0.08 | 0.19 | 0.27 |
| emoji test | 3.56 | 2.62 | 2.71 | 4.00 | 2.57 | 0.45 | 0.09 | 0.69 | 0.25 |

The same text again and again, which is the kinder measurement, GB/s:

| text | zwj | zwj, filter and table | zwj, table | xutf | fast-grapheme-segmenter | finl_unicode | bstr | unicode-segmentation | icu4x |
|---|---|---|---|---|---|---|---|---|---|
| English | 25.39 | 25.84 | 25.29 | 29.23 | 9.64 | 0.46 | 0.19 | 0.97 | 0.24 |
| Chinese | 23.29 | 7.02 | 2.33 | 1.45 | 1.36 | 0.54 | 0.12 | 0.45 | 0.26 |
| Russian | 22.78 | 5.11 | 1.62 | 0.63 | 0.98 | 0.47 | 0.08 | 0.28 | 0.28 |
| Japanese | 21.71 | 4.77 | 1.44 | 0.87 | 0.97 | 0.65 | 0.07 | 0.28 | 0.28 |
| Korean | 20.19 | 4.48 | 1.31 | 0.55 | 1.01 | 0.37 | 0.05 | 0.17 | 0.25 |
| Thai | 14.65 | 2.24 | 2.26 | 1.08 | 1.10 | 0.54 | 0.09 | 0.35 | 0.29 |
| Arabic | 15.48 | 3.71 | 1.95 | 0.80 | 1.02 | 0.47 | 0.08 | 0.33 | 0.26 |
| Tamil | 12.32 | 1.88 | 1.89 | 0.74 | 0.88 | 0.57 | 0.09 | 0.28 | 0.31 |
| Hindi | 8.12 | 1.61 | 1.61 | 0.56 | 0.60 | 0.47 | 0.08 | 0.19 | 0.27 |
| emoji test | 4.39 | 3.77 | 3.57 | 5.40 | 3.88 | 0.44 | 0.09 | 0.72 | 0.24 |

Short strings, ns a call. The first column is `count`, which makes no
bitmap:

| string | zwj, a count alone | zwj | zwj, filter and table | zwj, table | xutf | fast-grapheme-segmenter | finl_unicode | bstr | unicode-segmentation | icu4x |
|---|---|---|---|---|---|---|---|---|---|---|
| ASCII, 5 bytes | 3.8 | 8.8 | 8.8 | 8.8 | 3.8 | 10.4 | 12.2 | 23.8 | 10.8 | 25.1 |
| ASCII, 60 bytes | 5.3 | 9.7 | 9.7 | 9.7 | 3.9 | 16.4 | 141.5 | 378.3 | 61.4 | 251.9 |
| Czech, 29 bytes | 12.2 | 12.0 | 41.2 | 42.2 | 52.2 | 26.7 | 46.3 | 415.9 | 122.0 | 99.8 |
| Korean, 26 bytes | 12.3 | 12.0 | 31.1 | 31.3 | 35.9 | 24.6 | 36.5 | 463.7 | 121.3 | 83.8 |
| Czech, 275 bytes | 53.0 | 51.3 | 100.1 | 233.2 | 428.9 | 192.8 | 481.3 | 3756.5 | 1043.6 | 904.8 |
| Hindi, 118 bytes | 61.5 | 59.1 | 119.1 | 102.6 | 136.6 | 70.5 | 116.7 | 1658.0 | 612.9 | 242.7 |
| emoji with ZWJ, 27 bytes | 46.7 | 45.6 | 39.3 | 39.5 | 24.7 | 22.9 | 26.7 | 262.5 | 88.3 | 61.8 |
| emoji with ZWJ, 50 bytes | 64.2 | 63.4 | 74.2 | 68.8 | 41.1 | 39.4 | 65.5 | 517.9 | 131.8 | 164.2 |
| a flag and a mark in English, 76 bytes | 46.2 | 45.8 | 38.0 | 32.4 | 18.9 | 21.4 | 165.6 | 574.0 | 108.0 | 341.2 |

Where it loses. On the emoji test file every chunk goes to the kernel's
slow path, and `xutf` is faster there. On English passed again and
again `xutf` has a shorter path for ASCII; on a new text it has not. A
short string of ASCII costs a few nanoseconds more than there, and
more again where the bitmap is made and not only the count. A short
string with an emoji or a mark pays for what the kernel makes before
its first chunk: under 32 bytes it goes by the table for that, and so
does one with only a few code points of four bytes, an emoji or two in
a line of text; `xutf` and `fast-grapheme-segmenter` are still half the
time on those.

The scripts fall into two groups. Where marks are rare, nearly every
chunk passes the filter, with the kernel or without it. In Thai,
Arabic, Tamil and Hindi a chunk in every few holds a mark: with the
kernel the cost is the branch that tells the two kinds of chunk apart,
and without it the filter stands aside and the words do the work.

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
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench -- corpus/*.txt    # the tables above
cargo fuzz run clusters           # any bytes, every way the library has against unicode-segmentation
cargo fuzz run pieces             # every question of the pieces, lines and clusters of a part
cargo nextest run --target aarch64-unknown-linux-gnu   # the tests of the other architecture, under qemu
```

`corpus/` is not in the tree either: any UTF-8 text will do. The tests
need `ucd/`, and read `corpus/` if it is there.

## The tricks

Everything the library stands on, from the widest vectors down to a
word of 64 bits. None of them is new by itself; most come from JSON
parsers, UTF-8 validators and chess programs.

**With AVX-512.**

- *A table asked by a byte.* `vpermb` looks 64 bytes up in a table of
  64 and `vpermi2b` in one of 128, each byte by its own value. The
  hash, the filter, the rows of pictographs and the pairs of UTF-8 are
  all this one instruction.
- *A perfect hash by displacement.* A code point's key is its lead and
  the byte after. Every lead has an offset, and the slot is the next
  byte plus the offset, modulo 128. The offsets are fitted greedily,
  the leads with most keys first. A second table says whose a slot is,
  so a key that was never placed is told by one xor.
- *An interval by one subtraction.* `x - lo`, then less `len` with
  saturation, is zero exactly where `x` is in `lo..=lo+len`, and the
  interval may go around the end of the byte. One test for a zero byte
  (`vptestnmb`) says whether any code point of a chunk is in its.
- *A bit of a row for every byte.* The properties of a block of 64 code
  points are a word of 64 bits a property. `vpshufbitqmb` gives every
  byte of the chunk the bit of that word its low six bits name: one
  instruction asks a property of all the code points of a chunk. The
  two blocks last seen are kept in registers.
- *Three bytes compared at once.* A ZWJ is E2 80 8D: three xors and one
  ternary logic.
- *An addition that passes a run.* Where a run of ones is to be
  crossed, add a one at its start: the carry runs through and lands on
  the bit after. An Indic conjunct is a linker, marks, and a consonant,
  so `linker + pass` lands on the consonant. The carry out of the word
  is what the next chunk is handed. JSON parsers find the end of a
  string so.
- *The parity of a run*, as the backslashes of a string are told apart,
  those that escape from those escaped: a subtraction against a word of
  alternating bits. Regional indicators go by twos.
- *A change of coordinates.* `pext` by the mask of starts turns a bit a
  byte into a bit a code point, and `pdep` turns it back. In between,
  the code point after is a shift by one, whatever its bytes.
- *A code point with no branch.* Four bytes read as a number, their
  leading ones counted, and `pext` by the mask of that length.
- *The neighbour by a count of zeros.* The last code point under a bit
  that is not a mark is the highest set bit of a mask: `lzcnt`.
- *Hangul as arithmetic.* A syllable is three phases and a class is a
  first phase and a last. Whether a syllable is LV or LVT is its number
  modulo 28, and 4096 and 64 are both 8 modulo 28, so the residue is a
  sum of two lookups of its bytes.
- *A branch the bytes decide.* What sends a chunk to the slow path is a
  lead of four bytes or a ZWJ, seen before any table is asked.
- *A filter that learns to keep quiet.* After a chunk it stops, it is
  not asked for a while, and twice as long after every stop that comes
  soon.
- *Loads under a mask.* A short text is read where it lies, with no
  byte past its end touched and no copy made.
- *UTF-8 by masks.* The continuations must be where the leads want
  them: three masks of leads, shifted by one, two and three. Whether a
  lead and the byte after are a pair UTF-8 has is one lookup, one sum
  and its top bit. The same masks count code points and units of
  UTF-16.
- *Lines* are two compares and a bit carried.

**With AVX2.**

- *A table of 64 from tables of sixteen.* `vpshufb` looks a byte up in
  sixteen, and gives zero where the index has its top bit. Xor the
  index with a row's number and add 0x70 with saturation: an index of
  that row is left with its low four bits and no top bit, any other
  goes over the top. So every row is asked with all the indices and
  the answers are ored.
- *An unsigned compare* is a maximum and an equality.

**With NEON.**

- *A table of 64 in one instruction.* `tbl` over four registers; an
  index past the table gives zero, so a table of 128 is two lookups,
  the second by the index less 64, ored.
- *A mask out of a vector.* And with the weights of bits, then a sum
  across each half.

**Through hakmem.** Runs of ASCII 64 bytes a step and the count of bits
by whatever vectors the machine has, and the rank and select directory
over the bitmap.

**In a word of 64 bits.**

- *Tests of all bytes at once.* No byte with the top bit, none under
  0x20, none 0x7F: a subtraction and an and each, as on a chessboard.
- *Black magic bitboards.* Eight bytes from the start of a code point
  are a word. The bits that do not tell its kind are set, the word is
  multiplied by a number that goes with the lead, and the top sixteen
  bits of the product are where the kind is, in one table of 64 KiB.
  For leads of three and four bytes the number is made, not searched
  for.
- *The kernel's addition, inside a word.* A byte that lets a linker
  through is all ones, so the carry runs through whole bytes and from
  one word into the next.
- *A bit from every byte by a multiplication*, as the squares of a
  file are brought together.
- *The first blocker.* `x & -x` is the first byte that stops a run and
  one less is every bit below it, as the A/B bitboards take a ray.
- *A word of the answer kept in a register* until it is full.
- *The text read where it lies.* A word read across two writes of a
  copy waits for both.
- *A run that was short is not looked for again at once*: the machine
  alone for twice as many code points after every short run.

**The rules.**

- *A machine of 13 states* is the reference, and a table of it is the
  slow path. Its transition monoid has 23 elements and one group, Z2,
  which is why the rules have closed forms.
- *Classes that forget.* After some classes the machine is in one state
  whatever came before. They are worked out from the machine, not
  written down, and everything that skips text stands on them: the
  soft runs, the state after a run, and the clusters of a part of a
  text, which are found by walking back to such a code point.

**The answer.**

- *A bitmap, and a directory made when it is first needed.* Counting
  and iterating never need it.
- *Near before far.* The boundary before or after a byte is looked for
  in a few words of the bitmap by a count of zeros, and only then by
  rank and select.
- *A short text asks nothing of the allocator*: its bitmap is kept
  with the pieces, and a text of ASCII is told by a look.

## What is missing

A release: the crate depends on a [hakmem](https://github.com/mightsleep/hakmem)
that is not out yet. Streaming with the state carried between calls. A
kernel for NEON and for AVX2: other machines go by the table, with
the kernel's filter asked first. The
kernel written on hakmem rather than on raw intrinsics. On aarch64
the tests pass under qemu, and nothing has been timed there. Word,
sentence and line breaks are the same kind of machine and are not
planned yet.
