/-
Prints the axioms each main theorem depends on. Run with

    lake env lean Audit.lean

Every line should list only `propext`, `Classical.choice` and `Quot.sound`,
the three axioms of Lean's standard classical logic. `sorryAx` in any line
would mean an unfinished proof.

Every theorem and lemma stated under DiscreteQuant/ is listed here, the
supporting lemmas first and then the main theorems of formal/README.md.
`python audit.py` fails if one is missing, and gives the verdict.
-/
import DiscreteQuant

open DiscreteQuant

#print axioms gram_apply
#print axioms gram_transpose
#print axioms gram_eq_sum_outer
#print axioms gramOf_zero
#print axioms gramOf_cons
#print axioms quadratic_form_gram
#print axioms isPSD_zero
#print axioms outer_isPSD
#print axioms dotProduct_self_nonneg'
#print axioms dotProduct_sq_le
#print axioms ridge_boundedBelow
#print axioms BoundedBelow.injective
#print axioms gram_fromRows
#print axioms gramOf_add
#print axioms gram_eq_gramOf
#print axioms sq_error_identity
#print axioms sq_error_augmented
#print axioms gram_mul
#print axioms gram_isPSD
#print axioms gramOf_isPSD
#print axioms IsPSD.add
#print axioms IsPSD.congr
#print axioms sub_not_isPSD
#print axioms boundedBelow_of_isPSD_sub
#print axioms residual_bound
#print axioms existsUnique_solution
#print axioms ridge_bound_of_data
#print axioms bound_fails_without_hypothesis
#print axioms solution_of_integer_identity
#print axioms solution_unique_of_injective
#print axioms existence_without_uniqueness
#print axioms uniqueness_without_existence
#print axioms no_solution_of_witness
#print axioms det_ne_zero_of_mod
#print axioms integer_certificate
