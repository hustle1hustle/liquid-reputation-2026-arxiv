/-
  Paper.FreshStart: Proposition prop:freshstart (No free fresh start), claims (i)-(iv), in their
  deterministic and finite forms. What is formal here and what is not:

  (i)   `profit_le`, `no_plan_pays`, `reentry_pays_iff`: for ANY finite sequence of identities with
        frauds F_i ≤ S_i ≤ S̄ (the pathwise form of F1), profit ≤ N (x S̄ − c); so c ≥ x S̄ makes every plan
        unprofitable; with F_i = S_i = S̄ the profit is N (x S̄ − c), positive iff c < x S̄.
        The expectation step (optional stopping over the registration history) is NOT formalized.
  (ii)  `geomSum_closed`, `slot_mean_le`: the truncated mean of a geometric count, Σ_{k<K} r^k, satisfies
        Σ_{k<K} r^k · (1 − r) ≤ 1 for every horizon K; with r ≤ 1 − (1−p)^S̄ (`geomSum_mono`) the
        expected frauds per slot are ≤ S̄ (1−p)^{−S̄} whatever the horizon (`frauds_per_slot_le`).
  (iii) `rate_antitone` (rate M S̄/(E D + τ + 1) decreases in τ), `inv_share_affine`, and
        `first_detection_cdf_antitone`: (1 − a^k)/(1 − a^n) = A_k/A_n is nonincreasing in a = 1 − p,
        in cross-multiplied form A_k(b) A_n(a) ≤ A_k(a) A_n(b) for 0 ≤ a ≤ b, k ≤ n.
        The renewal-reward theorem itself is NOT formalized.
  (iv)  `price_window_iff`, `keep_name`: a price with x S̄ ≤ c ≤ W_H exists iff x S̄ ≤ W_H; discarding a
        name costs W(h) − W(0) + c ≥ c under monotone W.
-/
import Paper.Basic

namespace Paper

/-! ### (i) The price -/

/-- Coalition profit over a plan: each identity is (frauds F_i, credit S_i); it pays c and earns x F_i. -/
def profit (x c : Rat) : List (Rat × Rat) → Rat
  | [] => 0
  | (f, _) :: l => x * f - c + profit x c l

theorem profit_le {x c Sbar : Rat} (hx : 0 ≤ x) :
    ∀ l : List (Rat × Rat), (∀ p ∈ l, p.1 ≤ p.2 ∧ p.2 ≤ Sbar) →
      profit x c l ≤ (l.length : Rat) * (x * Sbar - c)
  | [], _ => by simp [profit]
  | (f, s) :: l, h => by
    simp only [profit, List.length_cons]
    have h0 := h (f, s) (by simp)
    have ih := @profit_le x c Sbar hx l (fun p hp => h p (by simp [hp]))
    have hfs : f ≤ Sbar := Rat.le_trans h0.1 h0.2
    have := mul_le_mul_l hfs hx
    push_cast; grind

/-- No renewal plan pays when c ≥ x S̄, whatever the plan, the revocation reach, p and τ. -/
theorem no_plan_pays {x c Sbar : Rat} (hx : 0 ≤ x) (hc : x * Sbar ≤ c) (l : List (Rat × Rat))
    (h : ∀ p ∈ l, p.1 ≤ p.2 ∧ p.2 ≤ Sbar) : profit x c l ≤ 0 := by
  have := @profit_le x c Sbar hx l h
  have hn : (0 : Rat) ≤ (l.length : Rat) := by exact_mod_cast Nat.zero_le _
  have : (l.length : Rat) * (x * Sbar - c) ≤ (l.length : Rat) * 0 :=
    mul_le_mul_l (by grind) hn
  grind

theorem profit_exact {x c Sbar : Rat} : ∀ l : List (Rat × Rat), (∀ p ∈ l, p.1 = Sbar) →
    profit x c l = (l.length : Rat) * (x * Sbar - c)
  | [], _ => by simp [profit]
  | (f, s) :: l, h => by
    simp only [profit, List.length_cons]
    have h0 : f = Sbar := h (f, s) (by simp)
    rw [profit_exact l (fun p hp => h p (by simp [hp])), h0]
    push_cast; grind

/-- When revocation does not cut the credit short (F_i = S_i = S̄), re-entry pays exactly when c < x S̄. -/
theorem reentry_pays_iff {x c Sbar : Rat} (l : List (Rat × Rat)) (hl : l ≠ [])
    (h : ∀ p ∈ l, p.1 = Sbar) : 0 < profit x c l ↔ c < x * Sbar := by
  rw [profit_exact l h]
  have hn : (0 : Rat) < (l.length : Rat) := by
    have : 0 < l.length := List.length_pos_iff.mpr hl
    exact_mod_cast this
  constructor
  · intro hp
    apply Rat.not_le.mp; intro hc
    have : (l.length : Rat) * (x * Sbar - c) ≤ (l.length : Rat) * 0 :=
      mul_le_mul_l (by grind) (Rat.le_of_lt hn)
    grind
  · intro hc
    exact Rat.mul_pos hn (by grind)

/-! ### Geometric partial sums -/

/-- A r K = Σ_{k<K} r^k. -/
def geomSum (r : Rat) : Nat → Rat
  | 0 => 0
  | K + 1 => geomSum r K + r ^ K

theorem geomSum_closed (r : Rat) : ∀ K, geomSum r K * (1 - r) + r ^ K = 1
  | 0 => by simp [geomSum]; grind
  | K + 1 => by
    have ih := geomSum_closed r K
    simp only [geomSum]; rw [Rat.pow_succ]; grind

theorem geomSum_nonneg {r : Rat} (hr : 0 ≤ r) : ∀ K, 0 ≤ geomSum r K
  | 0 => by simp [geomSum]
  | K + 1 => by
    simp only [geomSum]; have := geomSum_nonneg hr K; have := pow_nonneg' hr K; grind

theorem geomSum_mono {r r' : Rat} (hr : 0 ≤ r) (h : r ≤ r') : ∀ K, geomSum r K ≤ geomSum r' K
  | 0 => by simp [geomSum]
  | K + 1 => by
    simp only [geomSum]
    have := geomSum_mono hr h K; have := pow_le_pow_of_le hr h K; grind

theorem one_pow' : ∀ n : Nat, (1 : Rat) ^ n = 1
  | 0 => rfl
  | n + 1 => by rw [Rat.pow_succ, one_pow' n]; grind

/-! ### (ii) Memory, when revocation reaches one identity -/

/-- E[min(N, K)] = Σ_{k<K} Pr(N > k) = Σ_{k<K} r^k for a geometric count with failure probability r:
    bounded by 1/(1 − r) for every horizon K. Stated multiplied out. -/
theorem slot_mean_le {r : Rat} (hr : 0 ≤ r) (K : Nat) : geomSum r K * (1 - r) ≤ 1 := by
  have := geomSum_closed r K; have := pow_nonneg' hr K; grind

/-- Expected frauds per slot within any horizon of K identities: S̄ times the expected number of
    identities, where an identity is revoked with probability r ≤ 1 − s, s = (1−p)^S̄ > 0.
    Bound: S̄ · Σ_{k<K} r^k ≤ S̄ / s, independent of K. -/
theorem frauds_per_slot_le {Sbar r s : Rat} (hS : 0 ≤ Sbar) (hr : 0 ≤ r) (hs : 0 < s)
    (hrs : r ≤ 1 - s) (K : Nat) : Sbar * geomSum r K ≤ Sbar / s := by
  have hm := geomSum_mono hr hrs K
  have hb : geomSum (1 - s) K * s ≤ 1 := by
    have := slot_mean_le (r := 1 - s) (by grind) K; grind
  apply (le_div_iff hs).mpr
  have h1 : Sbar * geomSum r K * s ≤ Sbar * geomSum (1 - s) K * s := by
    apply mul_le_mul_r _ (Rat.le_of_lt hs); exact mul_le_mul_l hm hS
  have h2 : Sbar * (geomSum (1 - s) K * s) ≤ Sbar * 1 := mul_le_mul_l hb hS
  grind

/-- Probability that an identity's S frauds all go undetected, detections independent with prob. p. -/
def undetected (p : Rat) (S : Nat) : Rat := (1 - p) ^ S

/-- The coalition's expected frauds over any horizon: at most M S̄ (1−p)^{−S̄}, stated multiplied out
    (claim (ii) with r = 1 − (1−p)^S̄). -/
theorem coalition_frauds_le {p : Rat} (hp0 : 0 ≤ p) (hp1 : p < 1) (M S K : Nat) :
    (M : Rat) * ((S : Rat) * geomSum (1 - undetected p S) K) * undetected p S ≤ (M : Rat) * S := by
  have hs : 0 < undetected p S := by
    unfold undetected
    have : ∀ n : Nat, 0 < (1 - p) ^ n := by
      intro n; induction n with
      | zero => rw [Rat.pow_zero]; grind
      | succ n ih => rw [Rat.pow_succ]; exact Rat.mul_pos ih (by grind)
    exact this S
  have hS : (0 : Rat) ≤ (S : Rat) := by exact_mod_cast Nat.zero_le S
  have hM : (0 : Rat) ≤ (M : Rat) := by exact_mod_cast Nat.zero_le M
  have hr : 0 ≤ 1 - undetected p S := by
    unfold undetected
    have : (1 - p) ^ S ≤ 1 ^ S := pow_le_pow_of_le (by grind) (by grind) S
    have e : (1 : Rat) ^ S = 1 := one_pow' S
    grind
  have hb := slot_mean_le hr K
  have hb' : geomSum (1 - undetected p S) K * undetected p S ≤ 1 := by grind
  have h2 : (S : Rat) * (geomSum (1 - undetected p S) K * undetected p S) ≤ (S : Rat) * 1 :=
    mul_le_mul_l hb' hS
  have h3 : (M : Rat) * ((S : Rat) * (geomSum (1 - undetected p S) K * undetected p S)) ≤
      (M : Rat) * ((S : Rat) * 1) := mul_le_mul_l h2 hM
  grind

/-! ### (iii) Recycling, when the mark reaches the coalition -/

/-- The long-run rate M S̄ / (E D + τ + 1) does not increase in τ. -/
theorem rate_antitone {MS ED t1 t2 : Rat} (hMS : 0 ≤ MS) (hED : 0 ≤ ED) (h0 : 0 ≤ t1) (h : t1 ≤ t2) :
    MS / (ED + t2 + 1) ≤ MS / (ED + t1 + 1) := by
  have hp1 : 0 < ED + t1 + 1 := by grind
  have hp2 : 0 < ED + t2 + 1 := by grind
  apply (le_div_iff hp1).mpr
  have hq : 0 ≤ MS / (ED + t2 + 1) := by
    rw [Rat.div_def]; exact nonneg_mul hMS (Rat.le_of_lt (inv_pos_of_pos hp2))
  have e : MS / (ED + t2 + 1) * (ED + t2 + 1) = MS := Rat.div_mul_cancel (by grind)
  have := mul_le_mul_l (show ED + t1 + 1 ≤ ED + t2 + 1 by grind) hq
  grind

/-- The inverse share B (E D + τ + 1) / (M S̄) is affine in τ, with slope B / (M S̄). -/
theorem inv_share_affine (B ED MS t : Rat) :
    B * (ED + t + 1) / MS = B / MS * t + B * (ED + 1) / MS := by
  simp only [Rat.div_def]; grind

/-- Termwise step: b^j a^n ≤ a^j b^n for 0 ≤ a ≤ b and j ≤ n. -/
theorem cross_pow {a b : Rat} (ha : 0 ≤ a) (hab : a ≤ b) (j : Nat) :
    ∀ n, j ≤ n → b ^ j * a ^ n ≤ a ^ j * b ^ n
  | n, hjn => by
    induction n with
    | zero =>
      have : j = 0 := by omega
      subst this; grind
    | succ n ih =>
      rcases Nat.lt_or_ge j (n + 1) with hlt | hge
      · have ih' := ih (by omega)
        have hb : 0 ≤ b := Rat.le_trans ha hab
        rw [Rat.pow_succ, Rat.pow_succ]
        have h1 : b ^ j * a ^ n * a ≤ a ^ j * b ^ n * a := mul_le_mul_r ih' ha
        have h2 : a ^ j * b ^ n * a ≤ a ^ j * b ^ n * b :=
          mul_le_mul_l hab (nonneg_mul (pow_nonneg' ha j) (pow_nonneg' hb n))
        grind
      · have : j = n + 1 := by omega
        subst this; grind

theorem geomSum_cross {a b : Rat} (ha : 0 ≤ a) (hab : a ≤ b) (n : Nat) :
    ∀ k, k ≤ n → geomSum b k * a ^ n ≤ geomSum a k * b ^ n
  | 0, _ => by simp [geomSum]
  | k + 1, hk => by
    simp only [geomSum]
    have ih := geomSum_cross ha hab n k (by omega)
    have := cross_pow ha hab k n (by omega)
    grind

/-- Pr(G ≤ k) = A_k(a)/A_n(a) with A_m(a) = Σ_{j<m} a^j, a = 1 − p, does not increase in a
    (so the first detection index, and D, are stochastically nonincreasing in p). Cross-multiplied. -/
theorem first_detection_cdf_antitone {a b : Rat} (ha : 0 ≤ a) (hab : a ≤ b) (k : Nat) :
    ∀ d, geomSum b k * geomSum a (k + d) ≤ geomSum a k * geomSum b (k + d)
  | 0 => by grind
  | d + 1 => by
    have ih := first_detection_cdf_antitone ha hab k d
    have hx := geomSum_cross ha hab (k + d) k (by omega)
    show geomSum b k * geomSum a (k + d + 1) ≤ geomSum a k * geomSum b (k + d + 1)
    simp only [geomSum]
    grind

/-! ### (iv) Who pays -/

theorem price_window_iff (xS WH : Rat) : (∃ c, xS ≤ c ∧ c ≤ WH) ↔ xS ≤ WH := by
  constructor
  · rintro ⟨c, h1, h2⟩; exact Rat.le_trans h1 h2
  · intro h; exact ⟨xS, Rat.le_refl, h⟩

/-- Under monotone discovery (W 0 ≤ W h), discarding the name costs W h − W 0 + c ≥ c, and keeping the
    name (worth W h) beats a fresh start (worth W 0 − c) whenever c ≥ 0. -/
theorem keep_name (W : Nat → Rat) (h : Nat) (c : Rat) (hmono : W 0 ≤ W h) (hc : 0 ≤ c) :
    c ≤ W h - W 0 + c ∧ W 0 - c ≤ W h := by
  constructor <;> grind

/-! ### The paper's instance -/

/-- Claim (i) at the paper's numbers: x = 10, S̄ = 15.39 gives x S̄ = 153.9 (the "about 154" lower end). -/
theorem paper_xS : (10 : Rat) * (1539 / 100) = 1539 / 10 := by grind

end Paper
