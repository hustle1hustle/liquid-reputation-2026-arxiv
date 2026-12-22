/-
  Paper.Basic: small order and division lemmas over core `Rat` (no Mathlib), used by the other modules.
  Every statement here is elementary; they exist because core Lean ships `Rat` with few order lemmas.
-/
namespace Paper

theorem mul_le_mul_r {a b c : Rat} (h : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c :=
  Rat.mul_le_mul_of_nonneg_right h hc

theorem mul_le_mul_l {a b c : Rat} (h : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b :=
  Rat.mul_le_mul_of_nonneg_left h hc

theorem nonneg_mul {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := Rat.mul_nonneg ha hb

theorem pow_nonneg' {a : Rat} (ha : 0 ≤ a) (n : Nat) : 0 ≤ a ^ n := Rat.pow_nonneg ha

theorem inv_pos_of_pos {c : Rat} (hc : 0 < c) : 0 < c⁻¹ := by
  have hne : c ≠ 0 := by intro h; subst h; grind
  have h1 : c * c⁻¹ = 1 := Rat.mul_inv_cancel c hne
  -- if c⁻¹ ≤ 0 then c * c⁻¹ ≤ 0, contradiction
  apply Rat.not_le.mp
  intro hle
  have : c * c⁻¹ ≤ c * 0 := Rat.mul_le_mul_of_nonneg_left hle (Rat.le_of_lt hc)
  grind

/-- `a ≤ b / c ↔ a * c ≤ b` for `c > 0`. -/
theorem le_div_iff {a b c : Rat} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  have hne : c ≠ 0 := by intro h; subst h; grind
  have hi := inv_pos_of_pos hc
  have hci : c * c⁻¹ = 1 := Rat.mul_inv_cancel c hne
  rw [Rat.div_def]
  constructor
  · intro h
    have := mul_le_mul_r h (Rat.le_of_lt hc)
    have e : b * c⁻¹ * c = b := by
      rw [Rat.mul_assoc, Rat.mul_comm c⁻¹ c, hci, Rat.mul_one]
    grind
  · intro h
    have := mul_le_mul_r h (Rat.le_of_lt hi)
    have e : a * c * c⁻¹ = a := by rw [Rat.mul_assoc, hci, Rat.mul_one]
    grind

/-- `a < b / c ↔ a * c < b` for `c > 0`. -/
theorem lt_div_iff {a b c : Rat} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  have hne : c ≠ 0 := by intro e; subst e; grind
  have hi := inv_pos_of_pos hc
  have hci : c * c⁻¹ = 1 := Rat.mul_inv_cancel c hne
  constructor
  · intro h
    apply Rat.not_le.mp
    intro h2
    have h3 := mul_le_mul_r h2 (Rat.le_of_lt hi)
    have e : a * c * c⁻¹ = a := by rw [Rat.mul_assoc, hci, Rat.mul_one]
    rw [Rat.div_def] at h
    grind
  · intro h
    apply Rat.not_le.mp
    intro h2
    have e : b / c * c = b := Rat.div_mul_cancel hne
    have := mul_le_mul_r h2 (Rat.le_of_lt hc)
    grind

/-- `F * (x / F) = x` for a nonzero natural `F`: the passed share is split exactly. -/
theorem natCast_mul_div {x : Rat} {F : Nat} (h : F ≠ 0) : (F : Rat) * (x / F) = x := by
  have hF : (F : Rat) ≠ 0 := by exact_mod_cast h
  rw [Rat.mul_comm]; exact Rat.div_mul_cancel hF

/-- Powers are monotone on nonnegatives. -/
theorem pow_le_pow_of_le {a b : Rat} (ha : 0 ≤ a) (hab : a ≤ b) : ∀ n : Nat, a ^ n ≤ b ^ n
  | 0 => by simp
  | n + 1 => by
    rw [Rat.pow_succ, Rat.pow_succ]
    have ih := pow_le_pow_of_le ha hab n
    have hb : 0 ≤ b := Rat.le_trans ha hab
    have h1 : a ^ n * a ≤ b ^ n * a := mul_le_mul_r ih ha
    have h2 : b ^ n * a ≤ b ^ n * b := mul_le_mul_l hab (pow_nonneg' hb n)
    exact Rat.le_trans h1 h2

end Paper
