/-
Positive semidefiniteness of Gram matrices, of sums of outer products, and
its preservation under congruence.

Implementation contract: the evidence `CONSTRUCTED` of
`discrete_quant/dcm/certify/__init__.py` (`PsdEvidence`) and its propagation
in `discrete_quant/dcm/stats/sufficient.py`.
-/
import DiscreteQuant.Gram

open Matrix

namespace DiscreteQuant

variable {m n k : Type*}

/-- A rational matrix is positive semidefinite when it is symmetric and its
quadratic form is nowhere negative. This is the property the implementation
decides exactly with `psd_decide`. -/
def IsPSD [Fintype n] (M : Matrix n n ℚ) : Prop :=
  Mᵀ = M ∧ ∀ x : n → ℚ, 0 ≤ x ⬝ᵥ (M *ᵥ x)

/-- A sum of squares of rationals is not negative. -/
theorem dotProduct_self_nonneg' [Fintype n] (v : n → ℚ) : 0 ≤ v ⬝ᵥ v := by
  unfold dotProduct
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

/-- **A Gram matrix is positive semidefinite.** -/
theorem gram_isPSD [Fintype m] [Fintype n] (Z : Matrix m n ℚ) : IsPSD (gram Z) := by
  refine ⟨gram_transpose Z, fun x => ?_⟩
  rw [← quadratic_form_gram]
  exact dotProduct_self_nonneg' _

/-- The zero matrix is positive semidefinite (the empty dataset). -/
theorem isPSD_zero [Fintype n] : IsPSD (0 : Matrix n n ℚ) := by
  refine ⟨by simp, fun x => ?_⟩
  simp

/-- **Sums preserve positive semidefiniteness.** -/
theorem IsPSD.add [Fintype n] {M N : Matrix n n ℚ} (hM : IsPSD M) (hN : IsPSD N) :
    IsPSD (M + N) := by
  refine ⟨by rw [Matrix.transpose_add, hM.1, hN.1], fun x => ?_⟩
  rw [Matrix.add_mulVec, dotProduct_add]
  exact add_nonneg (hM.2 x) (hN.2 x)

/-- An outer product of a vector with itself is positive semidefinite. -/
theorem outer_isPSD [Fintype n] (z : n → ℚ) : IsPSD (vecMulVec z z) := by
  refine ⟨?_, fun x => ?_⟩
  · ext i j
    simp [vecMulVec_apply, mul_comm]
  · have h : x ⬝ᵥ (vecMulVec z z *ᵥ x) = (z ⬝ᵥ x) * (z ⬝ᵥ x) := by
      simp only [dotProduct, Matrix.mulVec, vecMulVec_apply]
      rw [Finset.sum_mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    rw [h]
    exact mul_self_nonneg _

/-- **A sum of outer products is positive semidefinite**, for any multiset of
observations. -/
theorem gramOf_isPSD [Fintype n] (s : Multiset (n → ℚ)) : IsPSD (gramOf s) := by
  induction s using Multiset.induction_on with
  | empty => simpa using (isPSD_zero : IsPSD (0 : Matrix n n ℚ))
  | cons z s ih =>
    rw [gramOf_cons]
    exact (outer_isPSD z).add ih

/-- **Congruence preserves positive semidefiniteness.** No hypothesis on `A`
is needed: it may be rectangular or singular. -/
theorem IsPSD.congr [Fintype n] [Fintype k] {M : Matrix n n ℚ} (hM : IsPSD M)
    (A : Matrix n k ℚ) : IsPSD (Aᵀ * M * A) := by
  refine ⟨?_, fun x => ?_⟩
  · rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hM.1,
      Matrix.mul_assoc]
  · have h : x ⬝ᵥ ((Aᵀ * M * A) *ᵥ x) = (A *ᵥ x) ⬝ᵥ (M *ᵥ (A *ᵥ x)) := by
      rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
        Matrix.vecMul_transpose]
    rw [h]
    exact hM.2 _

/-- Subtraction does not preserve positive semidefiniteness: removing an
observation that was never added can leave a matrix that is the Gram of no
dataset. This is why the implementation drops its evidence on removal. -/
theorem sub_not_isPSD :
    ¬ IsPSD ((0 : Matrix (Fin 1) (Fin 1) ℚ) - vecMulVec (fun _ => 1) (fun _ => 1)) := by
  intro h
  have := h.2 (fun _ => 1)
  simp [Matrix.mulVec, dotProduct, vecMulVec_apply] at this
  linarith

end DiscreteQuant
