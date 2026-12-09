# Friction

What hakmem did not hand over while this was written on it. A note goes
here instead of a workaround growing in this crate; what gets a second
user goes into hakmem.

## deposit

The pass is one line on a token, `cpu.pdep(window, starts)`, and costs
what the raw `_pdep_u64` did (0.8 to 1.7 ns a chunk, native or not).

- **No window on a bit stream.** `Words` reads one bit, ranks and
  selects; nothing reads the 64 bits at bit position `p` of a `[u64]`.
  Every bit reader wants it, with a decision about the word past the end.
  Here it is `deposit::window`, which reads one word too far.
- **No token for the features a function already has.** `segmented` is
  a `#[target_feature]` function, so the instructions are there, but
  the only ways to a token are `detect()` (a runtime check of what the
  attribute states) and `new_unchecked()`. Once every pass takes a
  token the attribute goes away and so does the question; until then
  the two worlds meet in an `expect`.
- **Levels are hakmem's, kernels have their own needs.** The first two
  passes want VBMI2 (`vpcompressb`) and BITALG (`vpshufbitqmb`). `X86V4`
  is v4 with VBMI and GFNI and promises neither, and a crate outside
  hakmem cannot add a level or ask for a feature by name. Ice Lake and
  Zen 4 have both, so the level could simply grow; the general question
  is what a kernel does when it needs one instruction more than a level.
