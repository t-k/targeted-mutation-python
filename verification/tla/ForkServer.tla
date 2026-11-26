---------------------------- MODULE ForkServer ---------------------------
VARIABLES state, owner, allowed, alive, group, connected, result
Vars == <<state, owner, allowed, alive, group, connected, result>>

Init ==
    /\ state = "idle" /\ owner = FALSE /\ allowed = FALSE
    /\ alive = FALSE /\ group = FALSE /\ connected = TRUE /\ result = FALSE

Fork ==
    /\ state = "idle" /\ connected
    /\ state' = "gated" /\ alive' = TRUE
    /\ UNCHANGED <<owner, allowed, group, connected, result>>

Ready ==
    /\ state = "gated" /\ connected
    /\ state' = "ready" /\ group' = TRUE
    /\ UNCHANGED <<owner, allowed, alive, connected, result>>

Register ==
    /\ state = "ready" /\ connected
    /\ state' = "registered" /\ owner' = TRUE
    /\ UNCHANGED <<allowed, alive, group, connected, result>>

Go ==
    /\ state = "registered" /\ connected
    /\ state' = "running" /\ allowed' = TRUE
    /\ UNCHANGED <<owner, alive, group, connected, result>>

Exit ==
    /\ state = "running"
    /\ state' = "exited" /\ alive' = FALSE
    /\ UNCHANGED <<owner, allowed, group, connected, result>>

Abort ==
    /\ state \in {"gated", "ready", "registered", "running", "exited"}
    /\ state' = "aborted" /\ connected' \in {connected, FALSE}
    /\ UNCHANGED <<owner, allowed, alive, group, result>>

Clean ==
    /\ state \in {"exited", "aborted"}
    /\ state' = "clean" /\ alive' = FALSE /\ group' = FALSE
    /\ result' = (state = "exited")
    /\ UNCHANGED <<owner, allowed, connected>>

Publish ==
    /\ state = "clean" /\ connected /\ result
    /\ state' = "reported"
    /\ UNCHANGED <<owner, allowed, alive, group, connected, result>>

Reuse ==
    /\ state = "reported" /\ connected
    /\ state' = "idle" /\ owner' = FALSE /\ allowed' = FALSE /\ result' = FALSE
    /\ UNCHANGED <<alive, group, connected>>

Next ==
    \/ Fork \/ Ready \/ Register \/ Go \/ Exit \/ Abort \/ Clean \/ Publish \/ Reuse
    \/ state \in {"clean", "reported"} /\ UNCHANGED Vars
Spec == Init /\ [][Next]_Vars

RegisteredBeforeGo == allowed => owner
OwnedSession == state = "running" => owner /\ group
ReapedBeforePublish == state = "reported" => result /\ ~alive /\ ~group
UnreachableAfterDisconnect == ~connected => state \in {"aborted", "clean"}
=============================================================================
