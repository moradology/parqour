# Encoding proofs

With [elan](https://github.com/leanprover/elan) installed, run from the repository root

```sh
cd proofs/lean
lake build
lake env lean check_axioms.lean
```

The toolchain pins Lean 4.36.0. The suite has no package dependencies.
The audit checks every declaration in the encoding module, including private
helpers, and reports the number of public theorems. Only `propext`,
`Classical.choice` and `Quot.sound` are allowed as axioms.

[Encoding.lean](ParqourProofs/Encoding.lean) models three parts of the reader by hand.

- [RLE](../../src/encoding/rle.rs) covers the header tag and count, byte counts for complete groups of eight, and the range of masked values. It leaves buffer access and final-group padding outside the model.
- [ULEB128](../../src/varint.rs) uses actual bytes and unbounded natural numbers. Decoding an encoded value returns that value and the untouched suffix. The five- and ten-byte limits apply to encoded 32- and 64-bit values. The model omits Rust's overflow checks and does not require arbitrary input bytes to be canonical.
- [ZigZag](../../src/compact.rs) uses fixed-width shifts, XOR and negation. The [encoder](../../src/encoding/tests.rs) and decoder undo each other in both directions for every positive width, including 32 and 64 bits.

These proofs do not establish that the Rust implementation matches the models.
