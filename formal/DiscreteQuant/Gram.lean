/-
Gram matrices of rational observations: additivity, the squared-error
identity, and congruence under a linear change of variables.

Implementation contract: `discrete_quant/dcm/stats/sufficient.py`
(`Gram.__add__`, `Gram.transform`) and
`discrete_quant/dcm/learn/quadratic.py` (`QuadraticProblem.objective`).
-/
import Mathlib

open Matrix

namespace DiscreteQuant

variable {m p n k : Type*}

/-- The Gram matrix `Zᵀ Z` of a table of observations. Each row of `Z` is one
observation; each column is one variable. With a column of ones among the
variables this is the augmented Gram of the implementation, holding the
count, the sums and the cross-products. -/
def gram [Fintype m] (Z : Matrix m n ℚ) : Matrix n n ℚ := Zᵀ * Z

/-- The entries of the Gram matrix are sums of products over observations. -/
theorem gram_apply [Fintype m] (Z : Matrix m n ℚ) (i j : n) : gram Z i j = ∑ r, Z r i * Z r j := by
  simp [gram, Matrix.mul_apply]

/-- The Gram matrix is symmetric. -/
theorem gram_transpose [Fintype m] (Z : Matrix m n ℚ) : (gram Z)ᵀ = gram Z := by
  simp [gram, Matrix.transpose_mul]

/-- The Gram matrix is the sum, over observations, of the outer product of the
observation with itself. -/
theorem gram_eq_sum_outer [Fintype m] (Z : Matrix m n ℚ) : gram Z = ∑ r, vecMulVec (Z r) (Z r) := by
  ext i j
  simp [gram_apply, Matrix.sum_apply, vecMulVec_apply]

/-! ### Additivity -/

/-- **Additivity for concatenated observations.** The Gram of two tables
stacked on top of each other is the sum of their Grams. -/
theorem gram_fromRows [Fintype m] [Fintype p] (Z₁ : Matrix m n ℚ) (Z₂ : Matrix p n ℚ) :
    gram (Matrix.fromRows Z₁ Z₂) = gram Z₁ + gram Z₂ := by
  unfold gram
  rw [Matrix.transpose_fromRows, Matrix.fromCols_mul_fromRows]

/-- The Gram of a multiset of observations: the sum of their outer products.
A multiset has no order, so this is the statement that the Gram does not
depend on the order of the observations. -/
def gramOf (s : Multiset (n → ℚ)) : Matrix n n ℚ := (s.map fun z => vecMulVec z z).sum

@[simp] theorem gramOf_zero : gramOf (0 : Multiset (n → ℚ)) = 0 := by simp [gramOf]

theorem gramOf_cons (z : n → ℚ) (s : Multiset (n → ℚ)) :
    gramOf (z ::ₘ s) = vecMulVec z z + gramOf s := by simp [gramOf]

/-- **Additivity over multiset union.** The Gram of the union (with
multiplicity) of two datasets is the sum of their Grams. -/
theorem gramOf_add (s t : Multiset (n → ℚ)) : gramOf (s + t) = gramOf s + gramOf t := by
  simp [gramOf]

/-- The table form and the multiset form agree. -/
theorem gram_eq_gramOf [Fintype m] (Z : Matrix m n ℚ) : gram Z = gramOf (Finset.univ.val.map fun r => Z r) := by
  rw [gram_eq_sum_outer]
  unfold gramOf
  rw [Multiset.map_map]
  rfl

/-! ### The squared-error objective -/

/-- The quadratic form of the Gram matrix is the sum of squares of `Z u`. -/
theorem quadratic_form_gram [Fintype m] [Fintype n] (Z : Matrix m n ℚ) (u : n → ℚ) :
    (Z *ᵥ u) ⬝ᵥ (Z *ᵥ u) = u ⬝ᵥ (gram Z *ᵥ u) := by
  unfold gram
  rw [← Matrix.mulVec_mulVec]
  conv_rhs => rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]

/-- **The squared-error identity.** For regressors `X`, response `y` and any
coefficients `β`, the residual sum of squares is determined by the three
statistics `G = Xᵀ X`, `h = Xᵀ y` and `q = y · y`:

`‖y - X β‖² = q - 2 β·h + β·G β`. -/
theorem sq_error_identity [Fintype m] [Fintype n] (X : Matrix m n ℚ) (y : m → ℚ) (β : n → ℚ) :
    (y - X *ᵥ β) ⬝ᵥ (y - X *ᵥ β)
      = y ⬝ᵥ y - 2 * (β ⬝ᵥ (Xᵀ *ᵥ y)) + β ⬝ᵥ (gram X *ᵥ β) := by
  have h : β ⬝ᵥ (Xᵀ *ᵥ y) = (X *ᵥ β) ⬝ᵥ y := by
    rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
  rw [← quadratic_form_gram, h]
  simp only [sub_dotProduct, dotProduct_sub]
  rw [dotProduct_comm y (X *ᵥ β)]
  ring

/-- **The same identity through the augmented Gram.** Put the response next
to the regressors, `Z = [X | y]`, and take `u = (β, -1)`. Then the residual
sum of squares is the quadratic form of the one matrix `Zᵀ Z` at `u`. -/
theorem sq_error_augmented [Fintype m] [Fintype n] (X : Matrix m n ℚ) (y : m → ℚ) (β : n → ℚ) :
    (X *ᵥ β - y) ⬝ᵥ (X *ᵥ β - y)
      = (Sum.elim β fun _ : Unit => (-1 : ℚ))
          ⬝ᵥ (gram (Matrix.fromCols X (Matrix.of fun i (_ : Unit) => y i))
                *ᵥ (Sum.elim β fun _ : Unit => (-1 : ℚ))) := by
  rw [← quadratic_form_gram, Matrix.fromCols_mulVec_sumElim]
  have h : (Matrix.of fun i (_ : Unit) => y i) *ᵥ (fun _ : Unit => (-1 : ℚ)) = -y := by
    ext i
    simp [Matrix.mulVec, dotProduct]
  rw [h, ← sub_eq_add_neg]

/-! ### Congruence -/

/-- **Congruence.** Replacing every observation `z` by `Aᵀ z` (new variables
that are linear combinations of the old ones, one per column of `A`) turns
the Gram `T` into `Aᵀ T A`. With a ones column among the variables this
covers affine maps: the offsets are the coefficients of that column. -/
theorem gram_mul [Fintype m] [Fintype n] (Z : Matrix m n ℚ) (A : Matrix n k ℚ) : gram (Z * A) = Aᵀ * gram Z * A := by
  simp [gram, Matrix.transpose_mul, Matrix.mul_assoc]

end DiscreteQuant
