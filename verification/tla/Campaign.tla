---------------------------- MODULE Campaign ----------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS Jobs, Workers
VARIABLES baseline, active, completed, stable, cached, matches, cancelled, closed,
          journal, opened, seeded

Vars == <<baseline, active, completed, stable, cached, matches, cancelled, closed,
          journal, opened, seeded>>

Init ==
    /\ baseline = "pending"
    /\ active = {}
    /\ completed = {}
    /\ stable = {}
    \* The journal on disk is intact, has a header torn by a crash (so it holds
    \* no record), or holds a malformed record.
    /\ journal \in {"valid", "torn_header", "corrupt"}
    /\ cached \in SUBSET Jobs
    /\ journal = "torn_header" => cached = {}
    /\ seeded = cached
    /\ opened = FALSE
    /\ matches \in BOOLEAN
    /\ cancelled = FALSE
    /\ closed = FALSE

Baseline(result) ==
    /\ baseline = "pending" /\ ~cancelled /\ ~closed
    /\ baseline' = result
    /\ UNCHANGED <<active, completed, stable, cached, matches, cancelled, closed, journal, opened, seeded>>

\* Opening validates every record before any job starts. A torn header is
\* rewritten; a malformed record ends the campaign without running anything.
Open ==
    /\ baseline = "passed" /\ ~opened /\ ~cancelled /\ ~closed
    /\ journal # "corrupt"
    /\ opened' = TRUE
    /\ journal' = IF journal = "torn_header" THEN "valid" ELSE journal
    /\ UNCHANGED <<baseline, active, completed, stable, cached, matches, cancelled, closed, seeded>>

Reject ==
    /\ baseline = "passed" /\ ~opened /\ ~closed
    /\ journal = "corrupt"
    /\ closed' = TRUE
    /\ UNCHANGED <<baseline, active, completed, stable, cached, matches, cancelled,
                   journal, opened, seeded>>

Start(j) ==
    /\ baseline = "passed" /\ opened /\ ~cancelled /\ ~closed
    /\ j \notin active \cup completed /\ Cardinality(active) < Workers
    /\ active' = active \cup {j}
    /\ UNCHANGED <<baseline, completed, stable, cached, matches, cancelled, closed,
                   journal, opened, seeded>>

Finish(j, evidence) ==
    /\ j \in active
    /\ active' = active \ {j}
    /\ completed' = IF cancelled THEN completed ELSE completed \cup {j}
    /\ stable' = IF evidence /\ ~cancelled THEN stable \cup {j} ELSE stable
    /\ UNCHANGED <<baseline, cached, matches, cancelled, closed, journal, opened, seeded>>

\* A verdict that finished before the interrupt is still journaled afterwards.
\* That is safe because Finish never marks a cancelled trial stable.
Commit(j) ==
    /\ opened /\ ~closed /\ matches /\ j \in stable \ cached
    /\ cached' = cached \cup {j}
    /\ UNCHANGED <<baseline, active, completed, stable, matches, cancelled, closed,
                   journal, opened, seeded>>

Recover(j) ==
    /\ baseline = "passed" /\ opened /\ ~cancelled /\ ~closed /\ matches
    /\ j \in cached /\ j \notin active \cup completed
    /\ completed' = completed \cup {j}
    /\ stable' = stable \cup {j}
    /\ UNCHANGED <<baseline, active, cached, matches, cancelled, closed, journal, opened, seeded>>

Cancel ==
    /\ ~cancelled /\ ~closed
    /\ cancelled' = TRUE
    /\ UNCHANGED <<baseline, active, completed, stable, cached, matches, closed,
                   journal, opened, seeded>>

Close ==
    /\ ~closed /\ active = {}
    /\ cancelled \/ baseline = "failed" \/ completed = Jobs
    /\ closed' = TRUE
    /\ UNCHANGED <<baseline, active, completed, stable, cached, matches, cancelled,
                   journal, opened, seeded>>

Next ==
    \/ \E r \in {"passed", "failed"}: Baseline(r)
    \/ \E j \in Jobs: Start(j) \/ Commit(j) \/ Recover(j)
    \/ \E j \in Jobs, evidence \in BOOLEAN: Finish(j, evidence)
    \/ Open \/ Reject \/ Cancel \/ Close
    \/ closed /\ UNCHANGED Vars

Spec == Init /\ [][Next]_Vars

TypeOK ==
    /\ baseline \in {"pending", "passed", "failed"}
    /\ active \subseteq Jobs /\ completed \subseteq Jobs
    /\ stable \subseteq Jobs /\ cached \subseteq Jobs
    /\ matches \in BOOLEAN /\ cancelled \in BOOLEAN /\ closed \in BOOLEAN
    /\ journal \in {"valid", "torn_header", "corrupt"}
    /\ opened \in BOOLEAN /\ seeded \subseteq Jobs

WorkerBound == Cardinality(active) <= Workers
NoReuseWhileActive == active \cap completed = {}
CompleteIsGated == (active # {} \/ completed # {}) => baseline = "passed"
StableWasCompleted == stable \subseteq completed
CleanClose == closed => active = {}
CorruptNeverRuns == journal = "corrupt" => active = {} /\ completed = {} /\ cached = seeded
JournalIsSound == cached \subseteq seeded \cup stable
RunsOnlyAfterOpen == (active # {} \/ completed # {}) => opened
=============================================================================
