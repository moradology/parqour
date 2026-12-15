import Init

namespace ParqourProofs

/- RLE run headers and complete groups in src/encoding/rle.rs. -/

theorem headerSplit (h : Nat) :
    (h &&& 1 = 0 ∨ h &&& 1 = 1) ∧ h = 2 * (h >>> 1) + (h &&& 1) := by
  rw [Nat.and_one_is_mod, Nat.shiftRight_eq_div_pow]
  change (h % 2 = 0 ∨ h % 2 = 1) ∧ h = 2 * (h / 2) + h % 2
  omega

/- Lane shifts and exclusive field ends in unpack_group. -/
theorem unpackU64Bounds (j W : Nat) (hj : j < 8) (hw : W ≤ 8) :
    j * W ≤ 56 ∧ j * W + W ≤ 64 := by
  have h : j * W ≤ 56 := Nat.mul_le_mul (show j ≤ 7 by omega) hw
  omega

theorem unpackU128Bounds (j W : Nat) (hj : j < 8) (_ : 9 ≤ W) (hw : W ≤ 16) :
    j * W ≤ 112 ∧ j * W + W ≤ 128 := by
  have h : j * W ≤ 112 := Nat.mul_le_mul (show j ≤ 7 by omega) hw
  omega

/- The last lane determines window::<W>(). The padded path takes a slice
   of that length from a 40-byte array. -/
theorem unpackSlidingBounds (j W : Nat) (hj : j < 8) (_ : 17 ≤ W) (hw : W ≤ 32) :
    j * W % 8 ≤ 7 ∧ j * W % 8 + W ≤ 39 ∧ 39 ≤ 64 ∧
    j * W / 8 + 8 ≤ 7 * W / 8 + 8 ∧ 7 * W / 8 + 8 ≤ 36 ∧ 36 ≤ 40 := by
  have h : j * W ≤ 7 * W := Nat.mul_le_mul_right W (by omega)
  omega

theorem extractionBound (word bw : Nat) :
    word &&& ((1 <<< bw) - 1) < 2 ^ bw := by
  rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_lt _ (Nat.two_pow_pos bw)

/- src/varint.rs checks the whole byte before masking the payload.
   These bounds concern its contribution at the last permitted shift. -/
theorem varintTerminal32 (b : Nat) : b ≤ 0x0F ↔ b * 2 ^ 28 < 2 ^ 32 := by
  change b ≤ 0x0F ↔ b * 2 ^ 28 < 16 * 2 ^ 28
  rw [Nat.mul_lt_mul_right (Nat.two_pow_pos 28)]
  omega

theorem varintTerminal64 (b : Nat) : b ≤ 1 ↔ b * 2 ^ 63 < 2 ^ 64 := by
  change b ≤ 1 ↔ b * 2 ^ 63 < 2 * 2 ^ 63
  rw [Nat.mul_lt_mul_right (Nat.two_pow_pos 63)]
  omega

/- ULEB128 in src/varint.rs, extended to arbitrary precision.
   Division removes seven bits. Adding 128 sets the continuation bit
   without changing the low seven bits. -/

def encodeVarint (v : Nat) : List UInt8 :=
  if _h : v < 128 then [UInt8.ofNat v]
  else UInt8.ofNat (v % 128 + 128) :: encodeVarint (v / 128)
termination_by v
decreasing_by omega

def decodeVarint : List UInt8 → Option (Nat × List UInt8)
  | [] => none
  | b :: bs =>
    if b.toNat < 128 then some (b.toNat, bs)
    else (decodeVarint bs).map fun (high, rest) => (b.toNat % 128 + 128 * high, rest)

theorem varintRoundtrip (v : Nat) (rest : List UInt8) :
    decodeVarint (encodeVarint v ++ rest) = some (v, rest) := by
  induction v using Nat.strongRecOn with
  | ind v ih =>
    rw [encodeVarint]
    split
    · have hb : (UInt8.ofNat v).toNat = v := by
        apply UInt8.toNat_ofNat_of_lt'
        change _ < 256
        omega
      rw [List.singleton_append, decodeVarint, hb]
      split
      · rfl
      · omega
    · have hb : (UInt8.ofNat (v % 128 + 128)).toNat = v % 128 + 128 := by
        apply UInt8.toNat_ofNat_of_lt'
        change _ < 256
        omega
      rw [List.cons_append, decodeVarint, hb]
      split
      · omega
      rw [ih (v / 128) (by omega)]
      have h : (v % 128 + 128) % 128 + 128 * (v / 128) = v := by omega
      change some ((v % 128 + 128) % 128 + 128 * (v / 128), rest) = some (v, rest)
      rw [h]

theorem varintLength (k : Nat) (hk : 0 < k) :
    ∀ v : Nat, v < 128 ^ k → (encodeVarint v).length ≤ k := by
  induction k with
  | zero => exact False.elim (Nat.lt_irrefl 0 hk)
  | succ k ih =>
    intro v hv
    rw [encodeVarint]
    split
    · exact hk
    · rw [Nat.pow_succ] at hv
      have h := (Nat.div_lt_iff_lt_mul (by decide : 0 < 128)).mpr hv
      have pos : 0 < k := by
        cases k with
        | zero =>
          change v < 128 at hv
          omega
        | succ => omega
      exact Nat.succ_le_succ (ih pos (v / 128) h)

theorem varintLength64 (v : Nat) (hv : v < 2 ^ 64) : (encodeVarint v).length ≤ 10 :=
  varintLength 10 (by decide) v (Nat.lt_of_lt_of_le hv (by decide))

theorem varintLength32 (v : Nat) (hv : v < 2 ^ 32) : (encodeVarint v).length ≤ 5 :=
  varintLength 5 (by decide) v (Nat.lt_of_lt_of_le hv (by decide))

/- ZigZag as in src/encoding/tests.rs and src/compact.rs.
   At width w + 1, bit w is the sign bit. -/

def zigzagEncode {w : Nat} (n : BitVec (w + 1)) : BitVec (w + 1) :=
  (n <<< (1 : Nat)) ^^^ n.sshiftRight w

def zigzagDecode {w : Nat} (u : BitVec (w + 1)) : BitVec (w + 1) :=
  (u >>> (1 : Nat)) ^^^ (-(u &&& 1))

private theorem signBit {w i : Nat} (n : BitVec (w + 1)) (hi : i ≤ w) :
    (n.sshiftRight w).getLsbD i = n.getLsbD w := by
  rw [BitVec.getLsbD_sshiftRight, BitVec.msb_eq_getLsbD_last]
  rw [decide_eq_false (show ¬ w + 1 ≤ i by omega)]
  split
  · have : i = 0 := by omega
    subst i
    simp
  · simp

private theorem maskBit {w i : Nat} (u : BitVec (w + 1)) (hi : i ≤ w) :
    (-(u &&& 1)).getLsbD i = u.getLsbD 0 := by
  have hpow : 1 < 2 ^ (w + 1) := by
    have : 2 ^ 1 ≤ 2 ^ (w + 1) := Nat.pow_le_pow_right (by omega) (by omega)
    omega
  have h1 : (1 : BitVec (w + 1)).toNat = 1 := by
    simp [Nat.mod_eq_of_lt hpow]
  have h0 : (u &&& 1).toNat = u.toNat % 2 := by
    rw [BitVec.toNat_and, h1]
    exact Nat.and_one_is_mod u.toNat
  have hbit : u.getLsbD 0 = (u.toNat % 2 == 1) := by
    change u.toNat.testBit 0 = (u.toNat % 2 == 1)
    rw [Nat.testBit_zero]
    cases Nat.mod_two_eq_zero_or_one u.toNat with
    | inl h => simp [h]
    | inr h => simp [h]
  cases Nat.mod_two_eq_zero_or_one u.toNat with
  | inl heven =>
    have hm : u &&& 1 = 0 := by
      apply BitVec.eq_of_toNat_eq
      rw [h0, heven]
      simp
    rw [hm, hbit, heven]
    simp
  | inr hodd =>
    have hm : u &&& 1 = 1 := by
      apply BitVec.eq_of_toNat_eq
      rw [h0, hodd, h1]
    rw [hm, hbit, hodd]
    simp [BitVec.neg_one_eq_allOnes, show i < w + 1 by omega]

private theorem encodeLow {w : Nat} (n : BitVec (w + 1)) :
    (zigzagEncode n).getLsbD 0 = n.getLsbD w := by
  rw [zigzagEncode, BitVec.getLsbD_xor, signBit n (Nat.zero_le w), BitVec.getLsbD_shiftLeft]
  simp

private theorem encodeSucc {w i : Nat} (n : BitVec (w + 1)) (hi : i < w) :
    (zigzagEncode n).getLsbD (i + 1) = (n.getLsbD i ^^ n.getLsbD w) := by
  rw [zigzagEncode, BitVec.getLsbD_xor, signBit n (show i + 1 ≤ w from hi), BitVec.getLsbD_shiftLeft]
  simp [hi]

private theorem decodeBit {w i : Nat} (u : BitVec (w + 1)) (hi : i ≤ w) :
    (zigzagDecode u).getLsbD i = (u.getLsbD (i + 1) ^^ u.getLsbD 0) := by
  rw [zigzagDecode, BitVec.getLsbD_xor, maskBit u hi, BitVec.getLsbD_ushiftRight,
      Nat.add_comm 1 i]

private theorem decodeTop {w : Nat} (u : BitVec (w + 1)) :
    (zigzagDecode u).getLsbD w = u.getLsbD 0 := by
  rw [decodeBit u (Nat.le_refl w), BitVec.getLsbD_of_ge u (w + 1) (Nat.le_refl _), Bool.false_xor]

private theorem xorCancel (x y : Bool) : ((x ^^ y) ^^ y) = x := by
  cases x <;> cases y <;> rfl

theorem zigzagDecodeEncode {w : Nat} (n : BitVec (w + 1)) :
    zigzagDecode (zigzagEncode n) = n := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  by_cases h : i = w
  · subst i
    rw [decodeTop, encodeLow]
  · rw [decodeBit (zigzagEncode n) (show i ≤ w by omega),
        encodeSucc n (show i < w by omega), encodeLow, xorCancel]

theorem zigzagEncodeDecode {w : Nat} (u : BitVec (w + 1)) :
    zigzagEncode (zigzagDecode u) = u := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  cases i with
  | zero => rw [encodeLow, decodeTop]
  | succ i =>
    rw [encodeSucc (zigzagDecode u) (show i < w by omega),
        decodeBit u (show i ≤ w by omega), decodeTop, xorCancel]

abbrev zigzagEncode64 : BitVec 64 → BitVec 64 := @zigzagEncode 63
abbrev zigzagDecode64 : BitVec 64 → BitVec 64 := @zigzagDecode 63
abbrev zigzagEncode32 : BitVec 32 → BitVec 32 := @zigzagEncode 31
abbrev zigzagDecode32 : BitVec 32 → BitVec 32 := @zigzagDecode 31

theorem zigzagDecodeEncode64 (n : BitVec 64) : zigzagDecode64 (zigzagEncode64 n) = n :=
  zigzagDecodeEncode (w := 63) n

theorem zigzagEncodeDecode64 (u : BitVec 64) : zigzagEncode64 (zigzagDecode64 u) = u :=
  zigzagEncodeDecode (w := 63) u

theorem zigzagDecodeEncode32 (n : BitVec 32) : zigzagDecode32 (zigzagEncode32 n) = n :=
  zigzagDecodeEncode (w := 31) n

theorem zigzagEncodeDecode32 (u : BitVec 32) : zigzagEncode32 (zigzagDecode32 u) = u :=
  zigzagEncodeDecode (w := 31) u

end ParqourProofs
