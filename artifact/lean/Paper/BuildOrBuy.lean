/-
  Paper.BuildOrBuy: Proposition prop:reuse (Build or buy), Section 5 / Appendix.

  A competence costs F to build; a specialist that built it serves a call at its own cost v0 and price v;
  a caller picks a bad provider with probability ω and then loses L; N principals need it once each.
  Proven, over the rationals:
    * `calls_iff`        : a principal calls rather than builds iff v + ω L < F (definition, restated)
    * `savings`          : all-build cost minus all-call cost = N (F − v0 − ω L) − F
    * `recovers_iff`     : for v > v0, k calls recover F iff k ≥ F / (v − v0)
    * `price_serves_both`: for N > 0, (N (v − v0) ≥ F ∧ v + ω L < F) ↔ (v0 + F/N ≤ v ∧ v < F − ω L)
    * `price_exists_iff` : such a v exists iff v0 + F/N < F − ω L
-/
import Paper.Basic

namespace Paper

/-- Expected cost to a principal of calling. -/
def callCost (v ω L : Rat) : Rat := v + ω * L

def calls (F v ω L : Rat) : Prop := callCost v ω L < F

theorem calls_iff (F v ω L : Rat) : calls F v ω L ↔ v + ω * L < F := Iff.rfl

/-- Total cost when all N build, and when all N call one specialist (who builds once). -/
def allBuild (N F : Rat) : Rat := N * F
def allCall (N F v0 ω L : Rat) : Rat := F + N * v0 + N * (ω * L)

theorem savings (N F v0 ω L : Rat) : allBuild N F - allCall N F v0 ω L = N * (F - v0 - ω * L) - F := by
  simp only [allBuild, allCall]; grind

theorem recovers_iff {F v v0 k : Rat} (h : v0 < v) : F ≤ k * (v - v0) ↔ F / (v - v0) ≤ k := by
  have hp : 0 < v - v0 := by grind
  -- F/(v−v0) ≤ k  ↔  F ≤ k (v − v0): flip le_div_iff by using the inverse
  have hne : v - v0 ≠ 0 := by grind
  have e : F / (v - v0) * (v - v0) = F := Rat.div_mul_cancel hne
  constructor
  · intro hk
    apply Rat.not_lt.mp; intro hlt
    have := (lt_div_iff hp).mp hlt
    grind
  · intro hk
    have := mul_le_mul_r hk (Rat.le_of_lt hp)
    grind

theorem price_serves_both {N F v v0 ω L : Rat} (hN : 0 < N) :
    (F ≤ N * (v - v0) ∧ v + ω * L < F) ↔ (v0 + F / N ≤ v ∧ v < F - ω * L) := by
  have hne : N ≠ 0 := by grind
  have e : F / N * N = F := Rat.div_mul_cancel hne
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨?_, by grind⟩
    -- F/N ≤ v − v0
    have : F / N ≤ v - v0 := by
      apply Rat.not_lt.mp; intro hlt
      have := (lt_div_iff hN).mp hlt
      grind
    grind
  · rintro ⟨h1, h2⟩
    refine ⟨?_, by grind⟩
    have : F / N ≤ v - v0 := by grind
    have := mul_le_mul_r this (Rat.le_of_lt hN)
    grind

theorem price_exists_iff {N F v0 ω L : Rat} (hN : 0 < N) :
    (∃ v, F ≤ N * (v - v0) ∧ v + ω * L < F) ↔ v0 + F / N < F - ω * L := by
  constructor
  · rintro ⟨v, hv⟩
    have := (price_serves_both hN).mp hv
    grind
  · intro h
    exact ⟨v0 + F / N, (price_serves_both hN).mpr ⟨Rat.le_refl, h⟩⟩

end Paper
