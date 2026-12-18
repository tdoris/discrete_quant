/-
The error bound for a candidate solution of a ridge system, with its
hypotheses stated, and existence and uniqueness of the exact solution.

Implementation contract: `certify_ridge` in
`discrete_quant/dcm/learn/linear.py` and `QuadraticProblem.certify_ridge` in
`discrete_quant/dcm/learn/quadratic.py`.
-/
import DiscreteQuant.Psd

open Matrix

namespace DiscreteQuant

variable {m n : Type*}

/-- `A` is bounded below by `μ`: its quadratic form is at least `μ ‖x‖²`
everywhere. For a symmetric matrix this says every eigenvalue is at least
`μ`; it is stated without eigenvalues so that it stays inside the rationals. -/
def BoundedBelow [Fintype n] (A : Matrix n n ℚ) (μ : ℚ) : Prop :=
  ∀ x : n → ℚ, μ * (x ⬝ᵥ x) ≤ x ⬝ᵥ (A *ᵥ x)

/-- The hypothesis in the form the implementation decides: `A - μ I` is
positive semidefinite. -/
theorem boundedBelow_of_isPSD_sub [Fintype n] [DecidableEq n] {A : Matrix n n ℚ} {μ : ℚ}
    (h : IsPSD (A - μ • (1 : Matrix n n ℚ))) : BoundedBelow A μ := by
  intro x
  have hx := h.2 x
  rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_sub,
    dotProduct_smul, smul_eq_mul] at hx
  linarith

/-- A ridge matrix `G + λ I` with `G` positive semidefinite is bounded below
by `λ`. This is the case in which the bound below may be taken to be the
penalty itself. -/
theorem ridge_boundedBelow [Fintype n] [DecidableEq n] {G : Matrix n n ℚ} (hG : IsPSD G)
    (lam : ℚ) : BoundedBelow (G + lam • (1 : Matrix n n ℚ)) lam := by
  intro x
  rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_add,
    dotProduct_smul, smul_eq_mul]
  have := hG.2 x
  linarith

/-- Cauchy-Schwarz for rational vectors. -/
theorem dotProduct_sq_le [Fintype n] (v w : n → ℚ) :
    (v ⬝ᵥ w) ^ 2 ≤ (v ⬝ᵥ v) * (w ⬝ᵥ w) := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ v w
  simpa [dotProduct, pow_two] using h

/-- **The residual bound.** Let `A` be bounded below by `μ > 0`, let `βs`
solve `A β = h` exactly, and let `β` be any candidate with residual
`r = A β - h`. Then

`μ² ‖β - βs‖² ≤ ‖r‖²`,

that is, `‖β - βs‖ ≤ ‖r‖ / μ`. Symmetry of `A` is not used. The hypothesis
`BoundedBelow A μ` cannot be dropped: see `bound_fails_without_hypothesis`. -/
theorem residual_bound [Fintype n] {A : Matrix n n ℚ} {μ : ℚ} (hμ : 0 < μ)
    (hA : BoundedBelow A μ) {h βs : n → ℚ} (hs : A *ᵥ βs = h) (β : n → ℚ) :
    μ ^ 2 * ((β - βs) ⬝ᵥ (β - βs)) ≤ (A *ᵥ β - h) ⬝ᵥ (A *ᵥ β - h) := by
  set e := β - βs with he
  have hr : A *ᵥ β - h = A *ᵥ e := by rw [he, Matrix.mulVec_sub, hs]
  rw [hr]
  set r := A *ᵥ e
  have hE : 0 ≤ e ⬝ᵥ e := dotProduct_self_nonneg' e
  have h1 : μ * (e ⬝ᵥ e) ≤ e ⬝ᵥ r := hA e
  have hcs : (e ⬝ᵥ r) ^ 2 ≤ (e ⬝ᵥ e) * (r ⬝ᵥ r) := dotProduct_sq_le e r
  rcases hE.eq_or_lt with h0 | hpos
  · rw [← h0, mul_zero]
    exact dotProduct_self_nonneg' r
  · have h2 : (μ * (e ⬝ᵥ e)) ^ 2 ≤ (e ⬝ᵥ r) ^ 2 :=
      pow_le_pow_left₀ (mul_nonneg hμ.le hE) h1 2
    have h3 : (μ ^ 2 * (e ⬝ᵥ e)) * (e ⬝ᵥ e) ≤ (r ⬝ᵥ r) * (e ⬝ᵥ e) := by
      calc (μ ^ 2 * (e ⬝ᵥ e)) * (e ⬝ᵥ e) = (μ * (e ⬝ᵥ e)) ^ 2 := by ring
        _ ≤ (e ⬝ᵥ r) ^ 2 := h2
        _ ≤ (e ⬝ᵥ e) * (r ⬝ᵥ r) := hcs
        _ = (r ⬝ᵥ r) * (e ⬝ᵥ e) := by ring
    exact le_of_mul_le_mul_right h3 hpos

/-- A matrix bounded below by a positive number has trivial kernel. -/
theorem BoundedBelow.injective [Fintype n] {A : Matrix n n ℚ} {μ : ℚ} (hμ : 0 < μ)
    (hA : BoundedBelow A μ) : Function.Injective A.mulVec := by
  intro x y hxy
  have h0 : A *ᵥ (x - y) = 0 := by rw [Matrix.mulVec_sub, hxy, sub_self]
  have h1 := hA (x - y)
  rw [h0, dotProduct_zero] at h1
  have h2 : (x - y) ⬝ᵥ (x - y) ≤ 0 := by
    by_contra hc
    have : 0 < μ * ((x - y) ⬝ᵥ (x - y)) := mul_pos hμ (not_le.mp hc)
    linarith
  have h3 : (x - y) ⬝ᵥ (x - y) = 0 := le_antisymm h2 (dotProduct_self_nonneg' _)
  exact sub_eq_zero.mp (dotProduct_self_eq_zero.mp h3)

/-- **Existence and uniqueness of the exact solution.** Under the hypothesis
of the bound the system `A β = h` has exactly one solution, so the `βs` of
`residual_bound` exists and the bound refers to a definite point. -/
theorem existsUnique_solution [Fintype n] [DecidableEq n] {A : Matrix n n ℚ} {μ : ℚ}
    (hμ : 0 < μ) (hA : BoundedBelow A μ) (h : n → ℚ) : ∃! β : n → ℚ, A *ᵥ β = h := by
  have hinj := hA.injective hμ
  have hdet : IsUnit A.det :=
    (Matrix.isUnit_iff_isUnit_det A).mp (Matrix.mulVec_injective_iff_isUnit.mp hinj)
  have hsol : A *ᵥ (A⁻¹ *ᵥ h) = h := by
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv A hdet, Matrix.one_mulVec]
  exact ⟨A⁻¹ *ᵥ h, hsol, fun y hy => hinj (hy.trans hsol.symm)⟩

/-- **The ridge bound from data.** For regressors `X`, a penalty `lam > 0`
on every coefficient, and any right-hand side, the system
`(Xᵀ X + lam I) β = h` has a unique solution `βs`, and every candidate `β`
satisfies `lam² ‖β - βs‖² ≤ ‖(Xᵀ X + lam I) β - h‖²`. Nothing has to be
decided about the matrix: it is a Gram matrix by construction. -/
theorem ridge_bound_of_data [Fintype m] [Fintype n] [DecidableEq n] (X : Matrix m n ℚ)
    {lam : ℚ} (hlam : 0 < lam) (h : n → ℚ) :
    ∃! βs : n → ℚ, (gram X + lam • (1 : Matrix n n ℚ)) *ᵥ βs = h ∧
      ∀ β : n → ℚ, lam ^ 2 * ((β - βs) ⬝ᵥ (β - βs))
        ≤ ((gram X + lam • (1 : Matrix n n ℚ)) *ᵥ β - h)
            ⬝ᵥ ((gram X + lam • (1 : Matrix n n ℚ)) *ᵥ β - h) := by
  have hA := ridge_boundedBelow (gram_isPSD X) lam
  obtain ⟨βs, hs, huniq⟩ := existsUnique_solution hlam hA h
  exact ⟨βs, ⟨hs, fun β => residual_bound hlam hA hs β⟩, fun y hy => huniq y hy.1⟩

/-- **The hypothesis is needed.** For the indefinite `G = -1/2` and penalty
`1` the matrix `G + 1` is `1/2`, which is not bounded below by `1`, and the
bound with `μ = 1` is false: the candidate `1` for the system `β / 2 = 0` is
at distance `1` from the solution `0` and has residual `1/2`. This is the
example of issue 1. -/
theorem bound_fails_without_hypothesis :
    ∃ (A : Matrix (Fin 1) (Fin 1) ℚ) (h βs β : Fin 1 → ℚ), A *ᵥ βs = h ∧
      ¬ ((1 : ℚ) ^ 2 * ((β - βs) ⬝ᵥ (β - βs)) ≤ (A *ᵥ β - h) ⬝ᵥ (A *ᵥ β - h)) := by
  refine ⟨fun _ _ => 1 / 2, 0, 0, fun _ => 1, Matrix.mulVec_zero _, ?_⟩
  simp [Matrix.mulVec, dotProduct]
  norm_num

end DiscreteQuant
