/-
  Paper.Delegation: Lemma `rule:conserved` (Bounded delegation amplification), Section 2 / Appendix G.

  Model. A delegation tree is a rose tree. Under fanout-normalized delegation a node holding mass `m`
  with `F ≥ 1` delegates passes `w * m / F` to each of them (rule b of the harness); a node without
  delegates passes nothing. `desc w m t` is the total mass conferred on the strict descendants of the
  root of `t` when the root holds `m` (one fact of mass `m`; by linearity this is the per-fact bound).

  Proven here, for every finite tree, every fanout pattern and every `0 ≤ w`:
    * `desc_le`        : desc w m t ≤ m * G w (depth t)              (G w h = Σ_{g=1}^h w^g)
    * `desc_full`      : equality when every path below the root reaches depth h
    * `G_closed`       : G w h * (1 - w) + w^(h+1) = w, hence
    * `G_le_ratio`     : G w h ≤ w / (1 - w) for 0 ≤ w < 1   (and `G_lt_ratio`, strict, for 0 < w < 1)
    * `cut_le`         : with the two-hop cut (the tree truncated at depth 2) the mass is ≤ m * (w + w^2)
    * `inherit_complete`: geometric inheritance on the complete F-ary tree of depth h gives m * G (F*w) h
  Numeric instances of the paper (F = 10, h = 3, w = 1/2): 0.875, 1.75 (cut, root included), 155.
-/
import Paper.Basic

namespace Paper

mutual
inductive Tree where
  | node : Forest → Tree
inductive Forest where
  | nil : Forest
  | cons : Tree → Forest → Forest
end

def Forest.len : Forest → Nat
  | .nil => 0
  | .cons _ f => f.len + 1

mutual
def depth : Tree → Nat
  | .node f => depthF f
def depthF : Forest → Nat
  | .nil => 0
  | .cons t f => max (depth t + 1) (depthF f)
end

/-- G w h = w + w^2 + ... + w^h. -/
def G (w : Rat) : Nat → Rat
  | 0 => 0
  | h + 1 => w + w * G w h

mutual
/-- Mass conferred on strict descendants, fanout-normalized delegation (rule b). -/
def desc (w : Rat) : Rat → Tree → Rat
  | m, .node f => descF w (w * m / (f.len : Rat)) f
/-- Each tree of the forest receives `s`, plus what it confers on its own descendants. -/
def descF (w : Rat) (s : Rat) : Forest → Rat
  | .nil => 0
  | .cons t f => s + desc w s t + descF w s f
end

/-! ### G: monotone, nonnegative, closed form -/

theorem G_nonneg {w : Rat} (hw : 0 ≤ w) : ∀ h, 0 ≤ G w h
  | 0 => by simp [G]
  | h + 1 => by
    simp only [G]
    have := nonneg_mul hw (G_nonneg hw h)
    grind

theorem G_succ_mono {w : Rat} (hw : 0 ≤ w) : ∀ h, G w h ≤ G w (h + 1)
  | 0 => by simp only [G]; grind
  | h + 1 => by
    have ih := G_succ_mono hw h
    show w + w * G w h ≤ w + w * G w (h + 1)
    have := mul_le_mul_l ih hw
    grind

theorem G_mono {w : Rat} (hw : 0 ≤ w) {a b : Nat} (hab : a ≤ b) : G w a ≤ G w b := by
  induction b with
  | zero => have : a = 0 := by omega
            subst this; exact Rat.le_refl
  | succ b ih =>
    rcases Nat.lt_or_ge a (b + 1) with h | h
    · exact Rat.le_trans (ih (by omega)) (G_succ_mono hw b)
    · have : a = b + 1 := by omega
      subst this; exact Rat.le_refl

theorem G_closed (w : Rat) : ∀ h, G w h * (1 - w) + w ^ (h + 1) = w
  | 0 => by simp [G]; grind
  | h + 1 => by
    have ih := G_closed w h
    simp only [G]
    rw [Rat.pow_succ]
    grind

theorem G_mul_le {w : Rat} (hw : 0 ≤ w) (h : Nat) : G w h * (1 - w) ≤ w := by
  have := G_closed w h
  have := pow_nonneg' hw (h + 1)
  grind

/-- The paper's bound Σ_{g=1}^h w^g ≤ w / (1 - w), for 0 ≤ w < 1. -/
theorem G_le_ratio {w : Rat} (hw : 0 ≤ w) (hw1 : w < 1) (h : Nat) : G w h ≤ w / (1 - w) := by
  have hpos : 0 < 1 - w := by grind
  exact (le_div_iff hpos).mpr (G_mul_le hw h)

/-- Strict for 0 < w < 1: no finite tree attains w / (1 - w). -/
theorem G_lt_ratio {w : Rat} (hw : 0 < w) (hw1 : w < 1) (h : Nat) : G w h < w / (1 - w) := by
  have hpos : 0 < 1 - w := by grind
  apply (lt_div_iff hpos).mpr
  have hc := G_closed w h
  -- w^(h+1) > 0
  have hp : 0 < w ^ (h + 1) := by
    have : ∀ n : Nat, 0 < w ^ n := by
      intro n; induction n with
      | zero => rw [Rat.pow_zero]; grind
      | succ n ih => rw [Rat.pow_succ]; exact Rat.mul_pos ih hw
    exact this _
  grind

/-! ### The amplification bound on every tree -/

mutual
theorem desc_le {w : Rat} (hw : 0 ≤ w) : ∀ (t : Tree) (m : Rat) (d : Nat),
    0 ≤ m → depth t ≤ d → desc w m t ≤ m * G w d
  | .node f, m, d, hm, hd => by
    simp only [desc]
    cases f with
    | nil => simp [descF]; exact nonneg_mul hm (G_nonneg hw d)
    | cons t f' =>
      -- the forest is nonempty, so its depth is at least 1 and d = d' + 1
      have hdF : depthF (.cons t f') ≤ d := by simpa [depth] using hd
      have hpos : 1 ≤ depthF (.cons t f') := by simp [depthF]; omega
      obtain ⟨d', rfl⟩ : ∃ d', d = d' + 1 := ⟨d - 1, by omega⟩
      have hn : (Forest.cons t f').len ≠ 0 := by simp [Forest.len]
      have hs : 0 ≤ w * m / ((Forest.cons t f').len : Rat) := by
        have h0 : (0 : Rat) < ((Forest.cons t f').len : Rat) := by
          exact_mod_cast Nat.pos_of_ne_zero hn
        rw [Rat.div_def]
        exact nonneg_mul (nonneg_mul hw hm) (Rat.le_of_lt (inv_pos_of_pos h0))
      have key := descF_le hw (Forest.cons t f') (w * m / ((Forest.cons t f').len : Rat)) d' hs hdF
      have hsplit : ((Forest.cons t f').len : Rat) * (w * m / ((Forest.cons t f').len : Rat)) = w * m :=
        natCast_mul_div hn
      -- descF ≤ n * s * (1 + G d') = w m (1 + G d') = m * G (d'+1)
      have e : ((Forest.cons t f').len : Rat) * (w * m / ((Forest.cons t f').len : Rat) * (1 + G w d'))
          = m * G w (d' + 1) := by
        simp only [G]; rw [← Rat.mul_assoc, hsplit]; grind
      rw [e] at key; exact key

theorem descF_le {w : Rat} (hw : 0 ≤ w) : ∀ (f : Forest) (s : Rat) (d : Nat),
    0 ≤ s → depthF f ≤ d + 1 → descF w s f ≤ (f.len : Rat) * (s * (1 + G w d))
  | .nil, s, d, _, _ => by simp [descF, Forest.len]
  | .cons t f, s, d, hs, hd => by
    simp only [descF, Forest.len]
    have ht : depth t ≤ d := by simp [depthF] at hd; omega
    have hf : depthF f ≤ d + 1 := by simp [depthF] at hd; omega
    have h1 := desc_le hw t s d hs ht
    have h2 := descF_le hw f s d hs hf
    push_cast
    grind
end

/-- Lemma rule:conserved, first inequality chain, for one fact of mass m ≥ 0 at the root. -/
theorem amplification_bound {w m : Rat} (hw : 0 ≤ w) (hw1 : w < 1) (hm : 0 ≤ m) (t : Tree) :
    desc w m t ≤ m * G w (depth t) ∧ m * G w (depth t) ≤ m * (w / (1 - w)) :=
  ⟨desc_le hw t m (depth t) hm (Nat.le_refl _), mul_le_mul_l (G_le_ratio hw hw1 _) hm⟩

/-! ### Equality: every path below the root reaches depth h -/

mutual
/-- `Full h t`: every path from the root of `t` has exactly h further generations. -/
def Full : Nat → Tree → Prop
  | 0, .node f => f = .nil
  | h + 1, .node f => f ≠ .nil ∧ FullF h f
def FullF (h : Nat) : Forest → Prop
  | .nil => True
  | .cons t f => Full h t ∧ FullF h f
end

mutual
theorem desc_full (w : Rat) : ∀ (h : Nat) (t : Tree) (m : Rat), Full h t → desc w m t = m * G w h
  | 0, .node f, m, hf => by
    simp only [Full] at hf; subst hf; simp [desc, descF, G]
  | h + 1, .node f, m, hf => by
    simp only [Full] at hf
    obtain ⟨hne, hff⟩ := hf
    simp only [desc]
    have hn : f.len ≠ 0 := by cases f with
      | nil => exact absurd rfl hne
      | cons _ _ => simp [Forest.len]
    rw [descF_full w h f _ hff]
    have hsplit : (f.len : Rat) * (w * m / (f.len : Rat)) = w * m := natCast_mul_div hn
    simp only [G]; rw [← Rat.mul_assoc, hsplit]; grind
theorem descF_full (w : Rat) : ∀ (h : Nat) (f : Forest) (s : Rat), FullF h f →
    descF w s f = (f.len : Rat) * (s * (1 + G w h))
  | _, .nil, _, _ => by simp [descF, Forest.len]
  | h, .cons t f, s, hf => by
    simp only [FullF] at hf
    simp only [descF, Forest.len]
    rw [desc_full w h t s hf.1, descF_full w h f s hf.2]
    push_cast; grind
end

/-! ### Two-hop cut: the tree truncated at depth 2 -/

mutual
def trunc : Nat → Tree → Tree
  | 0, .node _ => .node .nil
  | k + 1, .node f => .node (truncF k f)
def truncF (k : Nat) : Forest → Forest
  | .nil => .nil
  | .cons t f => .cons (trunc k t) (truncF k f)
end

mutual
theorem depth_trunc : ∀ (k : Nat) (t : Tree), depth (trunc k t) ≤ k
  | 0, .node _ => by simp [trunc, depth, depthF]
  | k + 1, .node f => by simp only [trunc, depth]; exact depthF_truncF k f
theorem depthF_truncF : ∀ (k : Nat) (f : Forest), depthF (truncF k f) ≤ k + 1
  | _, .nil => by simp [truncF, depthF]
  | k, .cons t f => by
    simp only [truncF, depthF]
    have := depth_trunc k t
    have := depthF_truncF k f
    omega
end

/-- With the two-hop cut the conferred mass is at most m (w + w^2), whatever the tree. -/
theorem cut_le {w m : Rat} (hw : 0 ≤ w) (hm : 0 ≤ m) (t : Tree) :
    desc w m (trunc 2 t) ≤ m * (w + w * w) := by
  have := desc_le hw (trunc 2 t) m 2 hm (depth_trunc 2 t)
  simp only [G] at this
  grind

/-! ### Geometric inheritance on the complete F-ary tree -/

mutual
/-- Geometric inheritance (rule a): each strict descendant at generation g receives m * w^g, undivided. -/
def inherit (w : Rat) : Rat → Tree → Rat
  | m, .node f => inheritF w (w * m) f
def inheritF (w : Rat) (s : Rat) : Forest → Rat
  | .nil => 0
  | .cons t f => s + inherit w s t + inheritF w s f
end

def replF (t : Tree) : Nat → Forest
  | 0 => .nil
  | n + 1 => .cons t (replF t n)

/-- The complete F-ary tree of depth h. -/
def complete (F : Nat) : Nat → Tree
  | 0 => .node .nil
  | h + 1 => .node (replF (complete F h) F)

theorem replF_len (t : Tree) : ∀ n, (replF t n).len = n
  | 0 => rfl
  | n + 1 => by simp [replF, Forest.len, replF_len t n]

theorem inheritF_repl (w s : Rat) (t : Tree) (v : Rat) (ht : inherit w s t = v) :
    ∀ n, inheritF w s (replF t n) = (n : Rat) * (s + v)
  | 0 => by simp [replF, inheritF]
  | n + 1 => by
    simp only [replF, inheritF]; rw [ht, inheritF_repl w s t v ht n]; push_cast; grind

theorem inherit_complete (w : Rat) (F : Nat) : ∀ (h : Nat) (m : Rat),
    inherit w m (complete F h) = m * G ((F : Rat) * w) h
  | 0, m => by simp [complete, inherit, inheritF, G]
  | h + 1, m => by
    simp only [complete, inherit]
    rw [inheritF_repl w (w * m) (complete F h) _ (inherit_complete w F h (w * m)) F]
    simp only [G]; grind

theorem descF_repl (w s : Rat) (t : Tree) (v : Rat) (ht : desc w s t = v) :
    ∀ n, descF w s (replF t n) = (n : Rat) * (s + v)
  | 0 => by simp [replF, descF]
  | n + 1 => by
    simp only [replF, descF]; rw [ht, descF_repl w s t v ht n]; push_cast; grind

theorem complete_full (F : Nat) (hF : F ≠ 0) : ∀ h, Full h (complete F h)
  | 0 => by simp [complete, Full]
  | h + 1 => by
    simp only [complete, Full]
    refine ⟨?_, ?_⟩
    · obtain ⟨k, rfl⟩ : ∃ k, F = k + 1 := ⟨F - 1, by omega⟩
      simp [replF]
    · have ih := complete_full F hF h
      have : ∀ n, FullF h (replF (complete F h) n) := by
        intro n; induction n with
        | zero => simp [replF, FullF]
        | succ n ihn => simp only [replF, FullF]; exact ⟨ih, ihn⟩
      exact this F

/-! ### The paper's numbers (F = 10, h = 3, w = 1/2) -/

theorem G_half_3 : G (1/2) 3 = 7/8 := by simp only [G]; grind
theorem G_five_3 : G 5 3 = 155 := by simp only [G]; grind

/-- 0.875: delegated mass below the root of the complete 10-ary tree of depth 3 at w = 1/2
    (printed as 1.875, or 1.88, with the root). -/
theorem paper_delegation_0875 : desc (1/2) 1 (complete 10 3) = 7/8 := by
  rw [desc_full (1/2) 3 (complete 10 3) 1 (complete_full 10 (by decide) 3)]; rw [G_half_3]; grind

/-- 155: geometric inheritance on the same tree (156 with the root). -/
theorem paper_inheritance_155 : inherit (1/2) 1 (complete 10 3) = 155 := by
  rw [inherit_complete]
  have : ((10 : Nat) : Rat) * (1/2) = 5 := by grind
  rw [this, G_five_3]; grind

/-- 1.75 with the root: the two-hop cut on the same tree gives at most w + w^2 = 3/4. -/
theorem paper_cut_075 : desc (1/2) 1 (trunc 2 (complete 10 3)) ≤ 3/4 := by
  have := cut_le (w := 1/2) (m := 1) (by grind) (by grind) (complete 10 3)
  have e : (1 : Rat) * (1/2 + 1/2 * (1/2)) = 3/4 := by grind
  rw [e] at this; exact this

end Paper
