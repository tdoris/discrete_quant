/-
Certificates for linear systems: what each one proves. Existence of a
solution and its uniqueness are separate facts with separate evidence.

Implementation contract: `IntegerSolution`, `Unique`, `AffineFamily` and
`Inconsistent` in `discrete_quant/dcm/operators/linalg.py`, checked by
`discrete_quant/dcm/certify/__init__.py`.
-/
import DiscreteQuant.Ridge

open Matrix

namespace DiscreteQuant

variable {m n : Type*}

/-- **Existence, from an integer identity.** If integers `b` and `d ≠ 0`
satisfy `A b = d h`, then `b / d` solves `A x = h`. Checking the hypothesis
takes one integer matrix-vector product and no division. -/
theorem solution_of_integer_identity [Fintype n] (A : Matrix m n ℚ) (h : m → ℚ) (b : n → ℤ)
    (d : ℤ) (hd : d ≠ 0) (hA : A *ᵥ (fun j => (b j : ℚ)) = (d : ℚ) • h) :
    A *ᵥ (fun j => (b j : ℚ) / d) = h := by
  have hd' : (d : ℚ) ≠ 0 := by exact_mod_cast hd
  have hv : (fun j => (b j : ℚ) / d) = (d : ℚ)⁻¹ • (fun j => (b j : ℚ)) := by
    ext j
    simp [div_eq_inv_mul]
  rw [hv, Matrix.mulVec_smul, hA, smul_smul, inv_mul_cancel₀ hd', one_smul]

/-- **Uniqueness, from injectivity.** If `A` has trivial kernel (full column
rank), a system `A x = h` has at most one solution. This says nothing about
whether one exists. -/
theorem solution_unique_of_injective [Fintype n] {A : Matrix m n ℚ}
    (hinj : Function.Injective A.mulVec) {h : m → ℚ} {x y : n → ℚ} (hx : A *ᵥ x = h)
    (hy : A *ᵥ y = h) : x = y :=
  hinj (hx.trans hy.symm)

/-- **Existence does not give uniqueness.** The system
`x + 2y = 1, 2x + 4y = 2` has the two solutions `(1, 0)` and `(-1, 1)`. A
certificate that only checks `A x = h` would accept either. -/
theorem existence_without_uniqueness :
    ∃ (A : Matrix (Fin 2) (Fin 2) ℚ) (h x y : Fin 2 → ℚ),
      A *ᵥ x = h ∧ A *ᵥ y = h ∧ x ≠ y := by
  refine ⟨!![1, 2; 2, 4], ![1, 2], ![1, 0], ![-1, 1], ?_, ?_, ?_⟩
  · ext i
    fin_cases i <;> simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · ext i
    fin_cases i <;> simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> norm_num
  · intro hxy
    have := congrFun hxy 0
    norm_num at this

/-- **Uniqueness does not give existence.** The matrix with the single column
`(1, 1)` has trivial kernel, and `x = 1, x = 2` has no solution. -/
theorem uniqueness_without_existence :
    ∃ (A : Matrix (Fin 2) (Fin 1) ℚ) (h : Fin 2 → ℚ),
      Function.Injective A.mulVec ∧ ¬ ∃ x : Fin 1 → ℚ, A *ᵥ x = h := by
  refine ⟨fun _ _ => 1, ![1, 2], ?_, ?_⟩
  · intro x y hxy
    have h0 := congrFun hxy 0
    simp [Matrix.mulVec, dotProduct] at h0
    ext i
    fin_cases i
    simpa using h0
  · rintro ⟨x, hx⟩
    have h0 := congrFun hx 0
    have h1 := congrFun hx 1
    simp [Matrix.mulVec, dotProduct] at h0 h1
    linarith

/-- **Inconsistency, from a witness.** A vector `w` with `wᵀ A = 0` and
`w · h ≠ 0` proves that `A x = h` has no solution. -/
theorem no_solution_of_witness [Fintype m] [Fintype n] (A : Matrix m n ℚ) (h w : m → ℚ)
    (hw : w ᵥ* A = 0) (hh : w ⬝ᵥ h ≠ 0) : ¬ ∃ x : n → ℚ, A *ᵥ x = h := by
  rintro ⟨x, rfl⟩
  apply hh
  rw [Matrix.dotProduct_mulVec, hw, zero_dotProduct]

/-- **A nonzero determinant modulo `p` certifies a nonzero determinant.** For
an integer matrix, if the determinant of its reduction modulo `p` is not
zero then its determinant over the rationals is not zero. The converse is
false, which is why the implementation may have to try another prime. -/
theorem det_ne_zero_of_mod [Fintype n] [DecidableEq n] (A : Matrix n n ℤ) (p : ℕ)
    (hp : (A.map (Int.cast : ℤ → ZMod p)).det ≠ 0) :
    (A.map (Int.cast : ℤ → ℚ)).det ≠ 0 := by
  have hz : A.det ≠ 0 := by
    intro h0
    apply hp
    have := (Int.castRingHom (ZMod p)).map_det A
    rw [RingHom.mapMatrix_apply] at this
    simpa [h0] using this.symm
  have hq := (Int.castRingHom ℚ).map_det A
  rw [RingHom.mapMatrix_apply] at hq
  intro h0
  apply hz
  have : ((A.det : ℤ) : ℚ) = 0 := by simpa [h0] using hq
  exact_mod_cast this

/-- **The integer-solution certificate, for a square system.** Integers `b`,
`d ≠ 0` and a number `p` with

* `A b = d h` over the integers, and
* `det A ≠ 0` modulo `p`

prove that `A x = h` has exactly one rational solution, and that it is
`b / d`. The first item gives existence, the second uniqueness. -/
theorem integer_certificate [Fintype n] [DecidableEq n] (A : Matrix n n ℤ) (h b : n → ℤ)
    (d : ℤ) (p : ℕ) (hd : d ≠ 0) (hA : A *ᵥ b = d • h)
    (hp : (A.map (Int.cast : ℤ → ZMod p)).det ≠ 0) :
    ∃! x : n → ℚ, (A.map (Int.cast : ℤ → ℚ)) *ᵥ x = fun i => (h i : ℚ) := by
  have hinj : Function.Injective (A.map (Int.cast : ℤ → ℚ)).mulVec :=
    Matrix.mulVec_injective_of_det_ne_zero (det_ne_zero_of_mod A p hp)
  have hAq : (A.map (Int.cast : ℤ → ℚ)) *ᵥ (fun j => (b j : ℚ))
      = (d : ℚ) • fun i => (h i : ℚ) := by
    ext i
    have hi := congrFun hA i
    simp only [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul] at hi
    simp only [Matrix.mulVec, dotProduct, Matrix.map_apply, Pi.smul_apply, smul_eq_mul]
    exact_mod_cast hi
  have hsol := solution_of_integer_identity (A.map (Int.cast : ℤ → ℚ)) (fun i => (h i : ℚ)) b d
    hd hAq
  exact ⟨fun j => (b j : ℚ) / d, hsol, fun y hy => solution_unique_of_injective hinj hy hsol⟩

end DiscreteQuant
