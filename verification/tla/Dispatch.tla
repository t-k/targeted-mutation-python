---------------------------- MODULE Dispatch ----------------------------
EXTENDS Naturals

\* Counts model interchangeable candidates. A running slot stays occupied
\* through cleanup, including while a peer is waiting to publish its result.
CONSTANTS BoundQueue, GuardStart, SerializeTemp, GuardHook, GuardResult
VARIABLES pending, queued, running, ready, stored, skipped, stopped, shared,
          hooking, waiting, lateStart, duringHook, badResult
vars == <<pending, queued, running, ready, stored, skipped, stopped, shared,
          hooking, waiting, lateStart, duringHook, badResult>>

Workers == IF shared /\ SerializeTemp THEN 1 ELSE 2
Limit == Workers * 4
Outstanding == queued + running + ready

Init ==
    /\ pending = 10
    /\ queued = 0 /\ running = 0 /\ ready = 0 /\ stored = 0 /\ skipped = 0
    /\ stopped = FALSE /\ shared \in BOOLEAN
    /\ hooking = FALSE /\ waiting = 0
    /\ lateStart = FALSE /\ duringHook = FALSE /\ badResult = FALSE

Submit ==
    /\ pending > 0 /\ ~stopped
    /\ (~BoundQueue \/ Outstanding < Limit)
    /\ pending' = pending - 1 /\ queued' = queued + 1
    /\ UNCHANGED <<running, ready, stored, skipped, stopped, shared,
                   hooking, waiting, lateStart, duringHook, badResult>>

Start ==
    /\ queued > 0 /\ running < Workers
    /\ (~GuardStart \/ ~stopped) /\ (~GuardHook \/ ~hooking)
    /\ queued' = queued - 1 /\ running' = running + 1
    /\ lateStart' = (lateStart \/ stopped)
    /\ duringHook' = (duringHook \/ hooking)
    /\ UNCHANGED <<pending, ready, stored, skipped, stopped, shared,
                   hooking, waiting, badResult>>

\* An overlay retry retains its submission slot.
Finish ==
    /\ ~hooking /\ running > 0
    /\ running' = running - 1
    /\ \/ /\ queued' = queued + 1 /\ ready' = ready
       \/ /\ queued' = queued /\ ready' = ready + 1
    /\ UNCHANGED <<pending, stored, skipped, stopped, shared,
                   hooking, waiting, lateStart, duringHook, badResult>>

BeginHook ==
    /\ ~hooking /\ running > 0 /\ hooking' = TRUE
    /\ UNCHANGED <<pending, queued, running, ready, stored, skipped, stopped, shared,
                   waiting, lateStart, duringHook, badResult>>

PeerFinishes ==
    /\ hooking /\ running > waiting + 1 /\ waiting' = waiting + 1
    /\ UNCHANGED <<pending, queued, running, ready, stored, skipped, stopped, shared,
                   hooking, lateStart, duringHook, badResult>>

HookSuccess ==
    /\ hooking /\ hooking' = FALSE /\ waiting' = 0
    /\ running' = running - 1
    /\ \/ /\ ready' = ready + 1 /\ queued' = queued
       \/ /\ ready' = ready /\ queued' = queued + 1
    /\ UNCHANGED <<pending, stored, skipped, stopped, shared,
                   lateStart, duringHook, badResult>>

\* The trigger completed before cleanup. Both waiting and still executing
\* peers lose their verdicts. Keep queued work visible to the start guard.
HookFailure ==
    /\ hooking /\ hooking' = FALSE /\ waiting' = 0 /\ stopped' = TRUE
    /\ running' = 0
    /\ LET leaked == IF GuardResult THEN 0 ELSE waiting
       IN /\ ready' = ready + 1 + leaked
          /\ skipped' = skipped + running - 1 - leaked
          /\ badResult' = (badResult \/ leaked > 0)
    /\ UNCHANGED <<pending, queued, stored, shared, lateStart, duringHook>>

\* Cancellation discards an interrupted hook's own attempt as well. Futures
\* already completed before interruption remain available for exactly one drain.
Interrupt ==
    /\ ~stopped /\ stopped' = TRUE
    /\ skipped' = skipped + running /\ running' = 0
    /\ hooking' = FALSE /\ waiting' = 0
    /\ UNCHANGED <<pending, queued, ready, stored, shared, lateStart, duringHook, badResult>>

Reject ==
    /\ stopped /\ pending + queued > 0
    /\ skipped' = skipped + pending + queued /\ pending' = 0 /\ queued' = 0
    /\ UNCHANGED <<running, ready, stored, stopped, shared,
                   hooking, waiting, lateStart, duringHook, badResult>>

Collect ==
    /\ ready > 0 /\ ready' = ready - 1 /\ stored' = stored + 1
    /\ UNCHANGED <<pending, queued, running, skipped, stopped, shared,
                   hooking, waiting, lateStart, duringHook, badResult>>

Next == Submit \/ Start \/ Finish \/ BeginHook \/ PeerFinishes \/ HookSuccess
        \/ HookFailure \/ Interrupt \/ Reject \/ Collect
        \/ (pending + Outstanding = 0 /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars
Bounded == Outstanding <= Limit
NoLateStart == ~lateStart
NoTempConflict == shared => running <= 1
NoStartDuringHook == ~duringHook
NoContaminatedResult == ~badResult
Accounted == pending + Outstanding + skipped + stored = 10
=============================================================================
