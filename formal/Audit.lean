/-
Prints the axioms each main theorem depends on. Run with

    lake env lean Audit.lean

Every line should list only `propext`, `Classical.choice` and `Quot.sound`,
the three axioms of Lean's standard classical logic. `sorryAx` in any line
would mean an unfinished proof.
-/
import DiscreteQuant

open DiscreteQuant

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
