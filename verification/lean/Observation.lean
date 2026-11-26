import Std.Tactic

/-! The Python observer stores one witness per order class. Its unshifted operator
    decision reads the first witness whose class changes. This model checks the
    class encoding and decision independently of Python's observation collection. -/
namespace TmtPython

inductive OrderClass where
  | less | equal | greater
  deriving DecidableEq

def OrderClass.index : OrderClass → Nat
  | .less => 0
  | .equal => 1
  | .greater => 2

inductive Comparison where
  | lt | le | gt | ge | eq | ne

def Comparison.outcome (op : Comparison) (relation : OrderClass) : Bool :=
  match op with
  | .lt => relation == .less
  | .le => relation != .greater
  | .gt => relation == .greater
  | .ge => relation != .less
  | .eq => relation == .equal
  | .ne => relation != .equal

def Comparison.mask : Comparison → BitVec 3
  | .lt => 1
  | .le => 3
  | .gt => 4
  | .ge => 6
  | .eq => 2
  | .ne => 5

theorem outcome_bit (op : Comparison) (relation : OrderClass) :
    op.mask.getLsbD relation.index = op.outcome relation := by
  cases op <;> cases relation <;> decide

private theorem mask_agreement (seen before after : BitVec 3) :
    (seen &&& (before ^^^ after) = 0#3) ↔
      ((seen.getLsbD 0 = true → before.getLsbD 0 = after.getLsbD 0) ∧
       (seen.getLsbD 1 = true → before.getLsbD 1 = after.getLsbD 1) ∧
       (seen.getLsbD 2 = true → before.getLsbD 2 = after.getLsbD 2)) := by
  bv_decide

theorem unchanged_for_seen_classes (seen : BitVec 3) (original mutant : Comparison) :
    (seen &&& (original.mask ^^^ mutant.mask) = 0#3) ↔
      (∀ relation, seen.getLsbD relation.index = true →
       original.outcome relation = mutant.outcome relation) := by
  rw [mask_agreement]
  constructor
  · rintro ⟨less, equal, greater⟩ relation present
    rw [← outcome_bit original relation, ← outcome_bit mutant relation]
    cases relation
    · exact less present
    · exact equal present
    · exact greater present
  · intro h
    refine ⟨?_, ?_, ?_⟩
    · intro present
      exact (outcome_bit original .less).trans ((h .less present).trans (outcome_bit mutant .less).symm)
    · intro present
      exact (outcome_bit original .equal).trans ((h .equal present).trans (outcome_bit mutant .equal).symm)
    · intro present
      exact (outcome_bit original .greater).trans ((h .greater present).trans (outcome_bit mutant .greater).symm)

def orderOf (left right : Int) : OrderClass :=
  if left < right then .less else if right < left then .greater else .equal

theorem compare_using_difference (left right : Int) :
    orderOf (left - right) 0 = orderOf left right := by
  have lower : left - right < 0 ↔ left < right := by omega
  have upper : 0 < left - right ↔ right < left := by omega
  simp only [orderOf, lower, upper]

theorem raise_ge_boundary (amount threshold : Int) :
    ((threshold ≤ amount) ↔ ¬ (threshold + 1 ≤ amount)) ↔ amount = threshold := by
  omega

theorem lower_ge_boundary (amount threshold : Int) :
    ((threshold ≤ amount) ↔ ¬ (threshold - 1 ≤ amount)) ↔ amount = threshold - 1 := by
  omega

end TmtPython
