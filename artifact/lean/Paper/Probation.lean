/-
  Paper.Probation: claim (v) of Proposition prop:freshstart (improve-conflict PROPOSED-4.4.md), deterministic part,
  and the bond's loss probability.

  A rule has a probation (c0, g, n): an arrival serves at most c0 deals per round in a context until it has g
  successes there, and is suspended in the context once it has n failures before that.

  * `credit_le`: an identity whose deals all fail (zero quality) and whose failures are observed r rounds late
    serves at most (n - 1) + c0 (r + 1) deals in total, whatever the horizon and whatever it does round by round.
    `credit_le_now` is r = 0: at most n + c0 - 1.
  * `coalition_round_le`: M slots under the probation cap take at most M c0 deals in a round.
  * `renewal_never_pays`: a renewal plan of identities, each with frauds F_i <= S_i <= n + c0 - 1, has
    profit <= N (x (n + c0 - 1) - c_id), so no plan pays when c_id >= x (n + c0 - 1).
  * `loss_eq_bin`: with one deal per round (c0 = 1) and independent outcomes of success probability q, the
    probability that an honest newcomer strikes out (n failures before g successes), defined by its first-step
    recursion `loss`, equals P(Bin(g + n - 1, q) < g) = Σ_{k<g} C(g+n-1, k) q^k (1-q)^(g+n-1-k).
  * `bond_window`: with B >= x (n + c0 - 1) the returner's profit per identity is <= 0, and pi B <= W_H bounds the
    honest newcomer's expected loss.

  Not formal here: that the simulator implements these rules (that is the differential, formal/diff_probation.py);
  for c0 > 1 the batching of a round (graduation checked before strike-out) only lowers the loss probability, which
  is not proved here.
-/
import Paper.Basic
import Paper.FreshStart

namespace Paper.Probation

/-! ### The newcomer credit of a zero-quality identity -/

/-- Σ_{i<H} d i -/
def sumTo (d : Nat → Nat) : Nat → Nat
  | 0 => 0
  | h + 1 => sumTo d h + d h

/-- Σ_{j<b} d (a + j) -/
def win (d : Nat → Nat) (a : Nat) : Nat → Nat
  | 0 => 0
  | b + 1 => win d a b + d (a + b)

theorem sumTo_add (d : Nat → Nat) (a : Nat) : ∀ b, sumTo d (a + b) = sumTo d a + win d a b
  | 0 => by simp [win]
  | b + 1 => by
    have ih := sumTo_add d a b
    show sumTo d (a + b) + d (a + b) = sumTo d a + (win d a b + d (a + b))
    omega

theorem win_le (d : Nat → Nat) (c0 a : Nat) (h : ∀ i, d i ≤ c0) : ∀ b, win d a b ≤ c0 * b
  | 0 => by simp [win]
  | b + 1 => by
    have ih := win_le d c0 a h b
    have := h (a + b)
    show win d a b + d (a + b) ≤ c0 * (b + 1)
    rw [Nat.mul_succ]; omega

/-- The deals d i of one identity in round i of a context under a probation (c0, ·, n) with failures observed
    r rounds late, for an identity whose deals all fail: at most c0 per round, and a deal in round i only while
    the failures observed by then (all deals of rounds before i - r) are fewer than n. -/
structure Plan (c0 n r : Nat) (d : Nat → Nat) : Prop where
  cap : ∀ i, d i ≤ c0
  gate : ∀ i, 0 < d i → sumTo d (i - r) < n

theorem credit_le {c0 n r : Nat} {d : Nat → Nat} (P : Plan c0 n r d) :
    ∀ H, sumTo d H ≤ (n - 1) + c0 * (r + 1)
  | 0 => by simp [sumTo]
  | H + 1 => by
    by_cases hz : d H = 0
    · have ih := credit_le P H
      show sumTo d H + d H ≤ _
      omega
    · have hg := P.gate H (Nat.pos_of_ne_zero hz)
      have hsplit : H + 1 = (H - r) + (H + 1 - (H - r)) := by omega
      have hw := win_le d c0 (H - r) P.cap (H + 1 - (H - r))
      have hb : H + 1 - (H - r) ≤ r + 1 := by omega
      have hm : c0 * (H + 1 - (H - r)) ≤ c0 * (r + 1) := Nat.mul_le_mul_left c0 hb
      rw [hsplit, sumTo_add]
      omega

/-- Outcomes observed at the end of each round (r = 0): at most n + c0 - 1 deals. -/
theorem credit_le_now {c0 n : Nat} {d : Nat → Nat} (P : Plan c0 n 0 d) (hn : 1 ≤ n) (H : Nat) :
    sumTo d H ≤ n + c0 - 1 := by
  have := credit_le P H
  simp only [Nat.zero_add, Nat.mul_one] at this
  omega

/-- M slots, each under the probation cap c0 in the round: at most M c0 deals. -/
theorem coalition_round_le (e : Nat → Nat) (c0 : Nat) (h : ∀ j, e j ≤ c0) (M : Nat) : sumTo e M ≤ M * c0 := by
  have := win_le e c0 0 h M
  have h0 : sumTo e (0 + M) = sumTo e 0 + win e 0 M := sumTo_add e 0 M
  simp only [Nat.zero_add, sumTo] at h0
  rw [h0, Nat.mul_comm]; omega

/-- No renewal plan pays: any finite sequence of identities, each with frauds F_i ≤ S_i ≤ n + c0 - 1. -/
theorem renewal_never_pays {x c : Rat} {c0 n : Nat} (hx : 0 ≤ x) (hc : x * ((n + c0 - 1 : Nat) : Rat) ≤ c)
    (l : List (Rat × Rat)) (hl : ∀ p ∈ l, p.1 ≤ p.2 ∧ p.2 ≤ ((n + c0 - 1 : Nat) : Rat)) :
    Paper.profit x c l ≤ 0 :=
  Paper.no_plan_pays hx hc l hl

/-- The paper's instance (c0, g, n) = (1, 3, 2), x = 10: credit 2, break-even identity price 20. -/
theorem paper_P1_credit {d : Nat → Nat} (P : Plan 1 2 0 d) (H : Nat) : sumTo d H ≤ 2 :=
  credit_le_now P (by decide) H

theorem paper_P1_price : (10 : Rat) * ((2 + 1 - 1 : Nat) : Rat) = 20 := by
  simp only [show 2 + 1 - 1 = 2 from rfl]; grind

/-! ### The bond: loss probability of an honest newcomer -/

/-- binomial coefficient, Pascal's recursion -/
def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | m + 1, k + 1 => choose m k + choose m (k + 1)

theorem choose_zero_of_lt : ∀ m k, m < k → choose m k = 0
  | 0, k + 1, _ => by simp [choose]
  | m + 1, k + 1, h => by
    simp only [choose]
    rw [choose_zero_of_lt m k (by omega), choose_zero_of_lt m (k + 1) (by omega)]
  | _, 0, h => by omega

/-- f q m a = Σ_{k<a} C(m, k) q^k (1-q)^(m-k) = P(Bin(m, q) < a) -/
def f (q : Rat) (m : Nat) : Nat → Rat
  | 0 => 0
  | a + 1 => f q m a + (choose m a : Rat) * q ^ a * (1 - q) ^ (m - a)

/-- strike-out probability by first-step analysis: a successes still needed to graduate, b failures left before
    strike-out; one deal per round, success with probability q. -/
def loss (q : Rat) : Nat → Nat → Rat
  | 0, _ => 0
  | _ + 1, 0 => 1
  | a + 1, b + 1 => q * loss q a (b + 1) + (1 - q) * loss q (a + 1) b

theorem f_step (q : Rat) (m : Nat) : ∀ a, f q (m + 1) (a + 1) = q * f q m a + (1 - q) * f q m (a + 1)
  | 0 => by
    simp only [f, choose, Rat.pow_zero, Nat.sub_zero]
    push_cast
    rw [Rat.pow_succ]; grind
  | a + 1 => by
    have ih := f_step q m a
    -- f (m+1) (a+2) = f (m+1) (a+1) + C(m+1, a+1) q^(a+1) p^(m-a)
    show f q (m + 1) (a + 1) + (choose (m + 1) (a + 1) : Rat) * q ^ (a + 1) * (1 - q) ^ (m + 1 - (a + 1))
      = q * (f q m a + (choose m a : Rat) * q ^ a * (1 - q) ^ (m - a))
        + (1 - q) * (f q m (a + 1) + (choose m (a + 1) : Rat) * q ^ (a + 1) * (1 - q) ^ (m - (a + 1)))
    have hs : m + 1 - (a + 1) = m - a := by omega
    rw [ih, hs]
    simp only [choose]
    push_cast
    by_cases ha : a + 1 ≤ m
    · have hp : (1 - q) * (1 - q) ^ (m - (a + 1)) = (1 - q) ^ (m - a) := by
        have : m - a = (m - (a + 1)) + 1 := by omega
        rw [this, Rat.pow_succ]; grind
      have hq : q ^ (a + 1) = q ^ a * q := Rat.pow_succ q a
      rw [hq]
      grind
    · have h0 : choose m (a + 1) = 0 := choose_zero_of_lt m (a + 1) (by omega)
      rw [h0]
      have hq : q ^ (a + 1) = q ^ a * q := Rat.pow_succ q a
      rw [hq]
      push_cast
      grind

theorem f_extra (q : Rat) (m : Nat) : ∀ j, f q m (m + 1 + j) = f q m (m + 1)
  | 0 => rfl
  | j + 1 => by
    have ih := f_extra q m j
    show f q m (m + 1 + j) + (choose m (m + 1 + j) : Rat) * _ * _ = _
    rw [choose_zero_of_lt m (m + 1 + j) (by omega), ih]
    push_cast; grind

theorem f_total (q : Rat) : ∀ m, f q m (m + 1) = 1
  | 0 => by simp [f, choose]; grind
  | m + 1 => by
    have h1 := f_step q m (m + 1)
    have h2 : f q m (m + 1 + 1) = f q m (m + 1) := f_extra q m 1
    rw [h1, h2, f_total q m]; grind

theorem loss_eq_bin (q : Rat) : ∀ a b, loss q a b = f q (a + b - 1) a
  | 0, b => by simp [loss, f]
  | a + 1, 0 => by
    simp only [loss, Nat.add_zero, Nat.add_sub_cancel]
    exact (f_total q a).symm
  | a + 1, b + 1 => by
    simp only [loss]
    rw [loss_eq_bin q a (b + 1), loss_eq_bin q (a + 1) b]
    have e1 : a + (b + 1) - 1 = a + b := by omega
    have e2 : a + 1 + b - 1 = a + b := by omega
    have e3 : a + 1 + (b + 1) - 1 = a + b + 1 := by omega
    rw [e1, e2, e3, f_step]

/-- The bond B, returned at graduation: B ≥ x (n + c0 − 1) leaves no returner profit per identity, and
    π B ≤ W_H keeps the honest newcomer's expected loss within W_H. -/
theorem bond_window {x B pi WH S : Rat} (hx : 0 ≤ x) (Sbar : Rat)
    (hcred : S ≤ Sbar) (hB : x * Sbar ≤ B) (hW : pi * B ≤ WH) :
    x * S - B ≤ 0 ∧ pi * B ≤ WH := by
  refine ⟨?_, hW⟩
  have := Paper.mul_le_mul_l hcred hx
  grind

/-- The paper's numbers, (g, n) = (3, 2): π(0.95) = 2243/160000 = 0.0140; π(0.7) = 0.3483. -/
theorem paper_pi_095 : loss (95 / 100) 3 2 = 2243 / 160000 := by
  rw [loss_eq_bin]; simp [f, choose]; grind

theorem paper_pi_07 : loss (7 / 10) 3 2 = 3483 / 10000 := by
  rw [loss_eq_bin]; simp [f, choose]; grind

end Paper.Probation
