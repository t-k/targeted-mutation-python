----------------------------- MODULE Subset -----------------------------
EXTENDS Naturals

\* One activated candidate and a peer with a potentially cacheable result.
\* An unusable overlay can require physical fallback. Only negative strategies
\* run a partial suite, whose outcome is independent of the complete selection.
CONSTANT Strategy
VARIABLES stage, full, subset, countTimeout, dirty, runs, fallback, verdict,
          journal, peer, peerStored
vars == <<stage, full, subset, countTimeout, dirty, runs, fallback, verdict,
          journal, peer, peerStored>>
Outcomes == {"passed", "failed", "timeout", "crash"}
Decide(outcome) ==
    CASE outcome = "passed" -> "survivor"
      [] outcome = "failed" \/ (outcome = "timeout" /\ countTimeout) -> "killed"
      [] OTHER -> "incomplete"

Init ==
    /\ full \in Outcomes /\ subset \in Outcomes
    /\ countTimeout \in BOOLEAN
    /\ stage = IF Strategy \in {"full", "cache"} THEN "run" ELSE "subset"
    /\ dirty = FALSE /\ runs = 0 /\ fallback = FALSE
    /\ verdict = "none" /\ journal = "none"
    /\ peer \in {"absent", "running"} /\ peerStored = FALSE

Speculate ==
    /\ stage = "subset"
    /\ runs' = runs + 1
    /\ LET shortcut == (Strategy = "failure" /\ subset = "failed")
                       \/ (Strategy = "timeout" /\ subset = "timeout")
       IN /\ verdict' = IF shortcut THEN Decide(subset) ELSE "none"
          /\ dirty' = (subset # "passed")
          /\ stage' = IF ~dirty' \/ Strategy = "dirty" THEN "run" ELSE "hooking"
    /\ UNCHANGED <<full, subset, countTimeout, fallback, journal, peer, peerStored>>

\* A bypassed overlay has no verdict. Its cleanup must succeed before retry.
UnusableOverlay ==
    /\ stage = "run" /\ runs = 0
    /\ runs' = 1 /\ fallback' = TRUE
    /\ dirty' \in BOOLEAN
    /\ stage' = IF dirty' THEN "hooking" ELSE "run"
    /\ UNCHANGED <<full, subset, countTimeout, verdict, journal, peer, peerStored>>

Run ==
    /\ stage = "run"
    /\ runs' = runs + 1
    /\ verdict' = Decide(IF dirty THEN "failed" ELSE full)
    /\ dirty' = (dirty \/ full # "passed")
    /\ stage' = IF dirty' THEN "hooking" ELSE "store"
    /\ UNCHANGED <<full, subset, countTimeout, fallback, journal, peer, peerStored>>

PeerFinishes ==
    /\ stage = "hooking" /\ peer = "running" /\ peer' = "waiting"
    /\ UNCHANGED <<stage, full, subset, countTimeout, dirty, runs, fallback,
                   verdict, journal, peerStored>>

Cleanup ==
    /\ stage = "hooking"
    /\ \/ /\ dirty' = FALSE
          /\ stage' = IF verdict = "none" THEN "run" ELSE "store"
          /\ peer' = IF peer = "waiting" THEN "complete" ELSE peer
       \/ /\ dirty' = TRUE
          /\ stage' = IF verdict = "none" THEN "blocked" ELSE "store"
          /\ peer' = IF peer \in {"waiting", "running"} THEN "tainted" ELSE peer
    /\ UNCHANGED <<full, subset, countTimeout, runs, fallback, verdict, journal, peerStored>>

Store ==
    /\ stage \in {"store", "blocked"}
    /\ journal' = IF verdict \in {"killed", "survivor"} THEN verdict ELSE "none"
    /\ peerStored' = (peer = "complete" \/ (peer = "tainted" /\ Strategy = "cache"))
    /\ stage' = "done"
    /\ UNCHANGED <<full, subset, countTimeout, dirty, runs, fallback, verdict, peer>>

Next == Speculate \/ UnusableOverlay \/ Run \/ PeerFinishes \/ Cleanup \/ Store
        \/ (stage = "done" /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars
NoFalseKill == verdict = "killed" => Decide(full) = "killed"
CleanStart == stage = "run" => ~dirty
OneReplay == runs <= (IF fallback THEN 2 ELSE 1)
SoundResume ==
    /\ (journal # "none" => journal = Decide(full) /\ journal # "incomplete")
    /\ (stage = "done" /\ verdict \in {"killed", "survivor"} => journal = verdict)
    /\ (peerStored => peer = "complete")
=============================================================================
