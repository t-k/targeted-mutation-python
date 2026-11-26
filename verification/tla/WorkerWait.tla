---------------------------- MODULE WorkerWait ----------------------------
EXTENDS TLC

VARIABLES backend, state, exited, result, cancelled
Vars == <<backend, state, exited, result, cancelled>>

Init ==
    /\ backend \in {"event", "fallback"}
    /\ state = "waiting"
    /\ exited = FALSE
    /\ result = "pending"
    /\ cancelled = FALSE

Exit ==
    /\ state \in {"waiting", "stopping"}
    /\ ~exited /\ exited' = TRUE
    /\ UNCHANGED <<backend, state, result, cancelled>>

Fallback ==
    /\ state = "waiting" /\ backend = "event"
    /\ backend' = "fallback"
    /\ UNCHANGED <<state, exited, result, cancelled>>

Ready ==
    /\ state = "waiting" /\ exited
    /\ state' = "cleaning" /\ result' = "exit"
    /\ UNCHANGED <<backend, exited, cancelled>>

Deadline ==
    /\ state = "waiting" /\ ~exited
    /\ state' = "stopping" /\ result' = "timeout"
    /\ UNCHANGED <<backend, exited, cancelled>>

Cancel ==
    /\ state = "waiting"
    /\ state' = "stopping" /\ result' = "cancel"
    /\ cancelled' = TRUE
    /\ UNCHANGED <<backend, exited>>

StopGroup ==
    /\ state = "stopping" /\ exited
    /\ state' = "cleaning"
    /\ UNCHANGED <<backend, exited, result, cancelled>>

CleanGroup ==
    /\ state = "cleaning"
    /\ state' = "reaped"
    /\ UNCHANGED <<backend, exited, result, cancelled>>

Finish ==
    /\ state = "reaped"
    /\ state' = "finished"
    /\ UNCHANGED <<backend, exited, result, cancelled>>

Next ==
    \/ Exit \/ Fallback \/ Ready \/ Deadline \/ Cancel \/ StopGroup \/ CleanGroup \/ Finish
    \/ state = "finished" /\ UNCHANGED Vars

Spec == Init /\ [][Next]_Vars

ReapedBeforeFinish == state \in {"reaped", "finished"} => exited
SuccessUsesExit == result = "exit" => exited /\ state \in {"cleaning", "reaped", "finished"}
NoExitAfterCancel == cancelled => result = "cancel"
NoUnownedTimeout ==
    result = "timeout" => state \in {"stopping", "cleaning", "reaped", "finished"}
=============================================================================
