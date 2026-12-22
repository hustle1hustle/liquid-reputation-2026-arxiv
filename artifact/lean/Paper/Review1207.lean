/-
  Paper.Review1207: exact fixtures added after the review of 7 December 2026 (Section 5 and Appendix
  "The price of a fresh start"). Deterministic arithmetic only.

  * `delay_immediate`, `delay_delayed`, `delay_sign`: one identity allowed ten frauds worth one each, an identity
    price of three, detection with probability 1/2 per fraud. Revoked at its first detected fraud it makes
    Σ_{k<10} (1/2)^k = 1023/512 frauds in expectation, for a profit of -513/512 = -1.001953125; with revocation
    delayed past all ten the profit is 7. The price 3 is below the sufficient price 10, so the sufficient-price
    claim is silent there: there is no converse.
  * `absorption_closed`, `absorption_le_two`: with one slot, a cap of one fraud and immediate revocation, the
    expected frauds over H rounds are Σ_{j<H} (1/2)^j = 2 (1 - (1/2)^H) ≤ 2, bounded in H, so the long-run rate
    is zero.
  * `delayed_cap`, `delayed_price`: probation (c0, g, n) = (1, 3, 2) with outcomes five rounds late: at most 7
    deals for an identity that never succeeds, and a sufficient price of 70 at x = 10 (20 with no lag).

  Not formal here: the conditional-expectation argument of claim (i), independence of detections, and the
  correspondence between these counting models and the simulator's timing.
-/
import Paper.FreshStart
import Paper.Probation
namespace Paper

theorem half_pow_nonneg : ∀ n : Nat, (0 : Rat) ≤ (1 / 2 : Rat) ^ n
  | 0 => by simp only [Rat.pow_zero]; grind
  | n + 1 => by
    have ih := half_pow_nonneg n
    rw [Rat.pow_succ]; grind

/-- Expected frauds under immediate revocation: E[min(G, 10)] = Σ_{k<10} (1/2)^k = 1023/512. -/
theorem delay_expected_frauds : geomSum (1 / 2 : Rat) 10 = 1023 / 512 := by
  have h := geomSum_closed (1 / 2 : Rat) 10
  have hp : (1 / 2 : Rat) ^ 10 = 1 / 1024 := by
    simp only [Rat.pow_succ, Rat.pow_zero]; grind
  rw [hp] at h; grind

/-- Profit with immediate revocation: 1023/512 · 1 − 3 = −513/512 (= −1.001953125). -/
theorem delay_immediate : geomSum (1 / 2 : Rat) 10 * 1 - 3 = -(513 / 512 : Rat) := by
  rw [delay_expected_frauds]; grind

/-- Profit with revocation delayed past all ten frauds: 10 · 1 − 3 = 7. -/
theorem delay_delayed : (10 : Rat) * 1 - 3 = 7 := by grind

/-- Same price, cap and detection probability; the delay changes the sign. -/
theorem delay_sign : geomSum (1 / 2 : Rat) 10 * 1 - 3 < 0 ∧ (0 : Rat) < (10 : Rat) * 1 - 3 := by
  rw [delay_immediate]; constructor <;> grind

/-- The price 3 is below the sufficient price x·ℓ = 1 · 10. -/
theorem delay_below_sufficient : (3 : Rat) < 1 * 10 := by grind

/-- One slot, cap one, immediate revocation, p = 1/2: E[F(H)] = Σ_{j<H} (1/2)^j = 2 (1 − (1/2)^H). -/
theorem absorption_closed (H : Nat) : geomSum (1 / 2 : Rat) H = 2 * (1 - (1 / 2 : Rat) ^ H) := by
  have h := geomSum_closed (1 / 2 : Rat) H
  grind

/-- Expected frauds are bounded by 2 for every horizon, so E[F(H)]/H tends to zero. -/
theorem absorption_le_two (H : Nat) : geomSum (1 / 2 : Rat) H ≤ 2 := by
  have h := absorption_closed H
  have hn := half_pow_nonneg H
  grind

/-- Probation (1, 3, 2), outcomes five rounds late: an identity that never succeeds serves at most 7 deals. -/
theorem delayed_cap {d : Nat → Nat} (P : Probation.Plan 1 2 5 d) (H : Nat) : Probation.sumTo d H ≤ 7 := by
  have := Probation.credit_le P H
  omega

/-- Sufficient prices at x = 10: 20 with outcomes read at the end of the round, 70 five rounds late. -/
theorem delayed_price : (10 : Rat) * ((2 - 1 + 1 * (5 + 1) : Nat) : Rat) = 70 ∧ (10 : Rat) * ((2 + 1 - 1 : Nat) : Rat) = 20 := by
  simp only [show 2 - 1 + 1 * (5 + 1) = 7 from rfl, show 2 + 1 - 1 = 2 from rfl]
  constructor <;> grind

end Paper
