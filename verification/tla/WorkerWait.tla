---------------------------- MODULE WorkerWait ----------------------------
EXTENDS TLC

VARIABLES backend, state, exited, result, cancelled, registered, reaped, signaled_after_reap
Vars == <<backend, state, exited, result, cancelled, registered, reaped, signaled_after_reap>>

Init ==
    /\ backend \in {"event", "fallback"}
    /\ state = "waiting"
    /\ exited = FALSE
    /\ result = "pending"
    /\ cancelled = FALSE
    /\ registered = TRUE
    /\ reaped = FALSE
    /\ signaled_after_reap = FALSE

Exit ==
    /\ state \in {"waiting", "stopping"}
    /\ ~exited /\ exited' = TRUE
    /\ UNCHANGED <<backend, state, result, cancelled, registered, reaped, signaled_after_reap>>

Fallback ==
    /\ state = "waiting" /\ backend = "event"
    /\ backend' = "fallback"
    /\ UNCHANGED <<state, exited, result, cancelled, registered, reaped, signaled_after_reap>>

Ready ==
    /\ state = "waiting" /\ exited
    /\ state' = "unregistering" /\ result' = "exit"
    /\ UNCHANGED <<backend, exited, cancelled, registered, reaped, signaled_after_reap>>

Deadline ==
    /\ state = "waiting" /\ ~exited
    /\ state' = "stopping" /\ result' = "timeout"
    /\ UNCHANGED <<backend, exited, cancelled, registered, reaped, signaled_after_reap>>

Cancel ==
    /\ registered
    /\ ~cancelled
    /\ cancelled' = TRUE
    /\ signaled_after_reap' = (signaled_after_reap \/ reaped)
    /\ result' = IF state = "waiting" THEN "cancel" ELSE result
    /\ state' = IF state = "waiting" THEN "stopping" ELSE state
    /\ UNCHANGED <<backend, exited, registered, reaped>>

StopGroup ==
    /\ state = "stopping" /\ exited
    /\ state' = "unregistering"
    /\ UNCHANGED <<backend, exited, result, cancelled, registered, reaped, signaled_after_reap>>

Unregister ==
    /\ state = "unregistering"
    /\ registered
    /\ registered' = FALSE
    /\ state' = "cleaning"
    /\ UNCHANGED <<backend, exited, result, cancelled, reaped, signaled_after_reap>>

CleanGroup ==
    /\ state = "cleaning"
    /\ ~registered
    /\ signaled_after_reap' = (signaled_after_reap \/ reaped)
    /\ state' = "reaping"
    /\ UNCHANGED <<backend, exited, result, cancelled, registered, reaped>>

Reap ==
    /\ state = "reaping"
    /\ ~registered
    /\ ~reaped
    /\ reaped' = TRUE
    /\ state' = "reaped"
    /\ UNCHANGED <<backend, exited, result, cancelled, registered, signaled_after_reap>>

Finish ==
    /\ state = "reaped"
    /\ state' = "finished"
    /\ UNCHANGED <<backend, exited, result, cancelled, registered, reaped, signaled_after_reap>>

Next ==
    \/ Exit \/ Fallback \/ Ready \/ Deadline \/ Cancel \/ StopGroup \/ Unregister \/ CleanGroup \/ Reap \/ Finish
    \/ state = "finished" /\ UNCHANGED Vars

Spec == Init /\ [][Next]_Vars

ReapedBeforeFinish == state \in {"reaped", "finished"} => exited /\ reaped /\ ~registered
NoSignalAfterReap == ~signaled_after_reap /\ (reaped => ~registered)
SuccessUsesExit == result = "exit" => exited /\ state \in {"unregistering", "cleaning", "reaping", "reaped", "finished"}
NoUnownedTimeout ==
    result = "timeout" => state \in {"stopping", "unregistering", "cleaning", "reaping", "reaped", "finished"}
=============================================================================
