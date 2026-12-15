# Encoding proofs

With [elan](https://github.com/leanprover/elan) installed, run from the repository root

```sh
cd proofs/lean
lake build
lake env lean check_axioms.lean
```

The toolchain pins Lean 4.36.0. The suite has no package dependencies.
The audit checks all declarations in `ParqourProofs.Encoding`, including
private helpers and generated declarations. It rejects local axioms, allows
only `propext`, `Classical.choice` and `Quot.sound` as axiom dependencies,
and requires exactly 17 named public theorems.

[Encoding.lean](ParqourProofs/Encoding.lean) contains hand-written models.
Lean does not establish that the Rust code implements them.

## RLE

For [`unpack_group`](../../src/encoding/rle.rs), the bounds apply to every lane
`j < 8` of a group with bit width `W`.

| Width | Load | Shift | Exclusive end of field |
| --- | --- | --- | --- |
| 1–8 | `u64` | `j * W ≤ 56` | ≤ 64 bits |
| 9–16 | `u128` | `j * W ≤ 112` | ≤ 128 bits |
| 17–32 | `u64` at byte `(j * W) / 8` | `(j * W) % 8 ≤ 7` | ≤ 39 bits |

Each sliding load ends by byte offset `(7 * W) / 8 + 8` (exclusive).
This window uses at most 36 of the 40 scratch bytes. Separate results cover
header decomposition and the range of masked values. The model omits actual
byte extraction, slice construction and final-group padding semantics.

## ULEB128

The unbounded codec decodes its own output to the original natural number
and untouched suffix. Its encoder uses at most five bytes for `u32` values
and ten for `u64` values.

Separate arithmetic results model the [overflow checks](../../src/varint.rs)
on the raw byte before masking. At shift 28 the fifth byte fits in 32 bits
exactly when it is at most `0x0F`. At shift 63 the tenth byte fits in 64 bits
exactly when it is at most `1`. These results do not model parser errors
or cursor advancement.

[RLE](../../src/encoding/rle.rs) calls the strict five-byte `decode_varint_u32`.
[CompactProtocol](../../src/compact.rs) decodes a `u64` and then applies
`u32::try_from`. For example, RLE rejects `80 80 80 80 80 00` (hex) at byte
five, while CompactProtocol reads all six bytes as zero.

## ZigZag

The [encoder](../../src/encoding/tests.rs) and [decoder](../../src/compact.rs)
models use fixed-width shifts, XOR and negation. They undo each other in
both directions for every positive width, including 32 and 64 bits.
