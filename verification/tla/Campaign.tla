---------------------------- MODULE Campaign ----------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS Jobs, Workers
VARIABLES baseline, active, completed, stable, cached, matches, cancelled, closed

Vars == <<baseline, active, completed, stable, cached, matches, cancelled, closed>>

Init ==
    /\ baseline = "pending"
    /\ active = {}
    /\ completed = {}
    /\ stable = {}
    /\ cached \in SUBSET Jobs
    /\ matches \in BOOLEAN
    /\ cancelled = FALSE
    /\ closed = FALSE

Baseline(result) ==
    /\ baseline = "pending" /\ ~cancelled /\ ~closed
    /\ baseline' = result
    /\ UNCHANGED <<active, completed, stable, cached, matches, cancelled, closed>>

Start(j) ==
    /\ baseline = "passed" /\ ~cancelled /\ ~closed
    /\ j \notin active \cup completed /\ Cardinality(active) < Workers
    /\ active' = active \cup {j}
    /\ UNCHANGED <<baseline, completed, stable, cached, matches, cancelled, closed>>

Finish(j, evidence) ==
    /\ j \in active
    /\ active' = active \ {j}
    /\ completed' = IF cancelled THEN completed ELSE completed \cup {j}
    /\ stable' = IF evidence /\ ~cancelled THEN stable \cup {j} ELSE stable
    /\ UNCHANGED <<baseline, cached, matches, cancelled, closed>>

Commit(j) ==
    /\ ~cancelled /\ ~closed /\ matches /\ j \in stable \ cached
    /\ cached' = cached \cup {j}
    /\ UNCHANGED <<baseline, active, completed, stable, matches, cancelled, closed>>

Recover(j) ==
    /\ baseline = "passed" /\ ~cancelled /\ ~closed /\ matches
    /\ j \in cached /\ j \notin active \cup completed
    /\ completed' = completed \cup {j}
    /\ stable' = stable \cup {j}
    /\ UNCHANGED <<baseline, active, cached, matches, cancelled, closed>>

Cancel ==
    /\ ~cancelled /\ ~closed
    /\ cancelled' = TRUE
    /\ UNCHANGED <<baseline, active, completed, stable, cached, matches, closed>>

Close ==
    /\ ~closed /\ active = {}
    /\ cancelled \/ baseline = "failed" \/ completed = Jobs
    /\ closed' = TRUE
    /\ UNCHANGED <<baseline, active, completed, stable, cached, matches, cancelled>>

Next ==
    \/ \E r \in {"passed", "failed"}: Baseline(r)
    \/ \E j \in Jobs: Start(j) \/ Commit(j) \/ Recover(j)
    \/ \E j \in Jobs, evidence \in BOOLEAN: Finish(j, evidence)
    \/ Cancel \/ Close
    \/ closed /\ UNCHANGED Vars

Spec == Init /\ [][Next]_Vars

TypeOK ==
    /\ baseline \in {"pending", "passed", "failed"}
    /\ active \subseteq Jobs /\ completed \subseteq Jobs
    /\ stable \subseteq Jobs /\ cached \subseteq Jobs
    /\ matches \in BOOLEAN /\ cancelled \in BOOLEAN /\ closed \in BOOLEAN

WorkerBound == Cardinality(active) <= Workers
NoReuseWhileActive == active \cap completed = {}
CompleteIsGated == (active # {} \/ completed # {}) => baseline = "passed"
StableWasCompleted == stable \subseteq completed
CleanClose == closed => active = {}
=============================================================================
