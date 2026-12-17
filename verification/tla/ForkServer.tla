---------------------------- MODULE ForkServer ---------------------------
VARIABLES state, owner, allowed, alive, group, connected, result,
          timeout_req, timed_out, published_kind
Vars == <<state, owner, allowed, alive, group, connected, result,
          timeout_req, timed_out, published_kind>>

Init ==
    /\ state = "idle" /\ owner = FALSE /\ allowed = FALSE
    /\ alive = FALSE /\ group = FALSE /\ connected = TRUE /\ result = FALSE
    /\ timeout_req = FALSE /\ timed_out = FALSE /\ published_kind = "none"

DrainStaleTimeout ==
    /\ state = "idle" /\ connected /\ timeout_req
    /\ timeout_req' = FALSE
    /\ UNCHANGED <<state, owner, allowed, alive, group, connected, result,
                   timed_out, published_kind>>

Fork ==
    /\ state = "idle" /\ connected /\ ~timeout_req
    /\ state' = "gated" /\ alive' = TRUE
    /\ UNCHANGED <<owner, allowed, group, connected, result,
                   timeout_req, timed_out, published_kind>>

Ready ==
    /\ state = "gated" /\ connected
    /\ state' = "ready" /\ group' = TRUE
    /\ UNCHANGED <<owner, allowed, alive, connected, result,
                   timeout_req, timed_out, published_kind>>

Register ==
    /\ state = "ready" /\ connected
    /\ state' = "registered" /\ owner' = TRUE
    /\ UNCHANGED <<allowed, alive, group, connected, result,
                   timeout_req, timed_out, published_kind>>

Go ==
    /\ state = "registered" /\ connected
    /\ state' = "running" /\ allowed' = TRUE
    /\ UNCHANGED <<owner, alive, group, connected, result,
                   timeout_req, timed_out, published_kind>>

Exit ==
    /\ state = "running"
    /\ state' = "exited" /\ alive' = FALSE
    /\ UNCHANGED <<owner, allowed, group, connected, result,
                   timeout_req, timed_out, published_kind>>

SendTimeout ==
    /\ state \in {"running", "exited", "clean", "reported"} /\ connected /\ ~timeout_req
    /\ timeout_req' = TRUE
    /\ UNCHANGED <<state, owner, allowed, alive, group, connected, result,
                   timed_out, published_kind>>

HandleTimeoutRunning ==
    /\ state = "running" /\ connected /\ timeout_req
    /\ state' = "timed_out" /\ timed_out' = TRUE /\ timeout_req' = FALSE
    /\ UNCHANGED <<owner, allowed, alive, group, connected, result, published_kind>>

HandleTimeoutAfterExit ==
    /\ state = "exited" /\ connected /\ timeout_req
    /\ timeout_req' = FALSE
    /\ UNCHANGED <<state, owner, allowed, alive, group, connected, result,
                   timed_out, published_kind>>

Abort ==
    /\ state \in {"gated", "ready", "registered", "running", "exited", "timed_out"}
    /\ state' = "aborted" /\ connected' \in {connected, FALSE}
    /\ UNCHANGED <<owner, allowed, alive, group, result,
                   timeout_req, timed_out, published_kind>>

Clean ==
    /\ state \in {"exited", "timed_out", "aborted"}
    /\ state' = "clean" /\ alive' = FALSE /\ group' = FALSE
    /\ result' = (state \in {"exited", "timed_out"})
    /\ UNCHANGED <<owner, allowed, connected, timeout_req, timed_out, published_kind>>

Publish ==
    /\ state = "clean" /\ connected /\ result
    /\ state' = "reported"
    /\ published_kind' = IF timed_out THEN "timeout" ELSE "exit"
    /\ UNCHANGED <<owner, allowed, alive, group, connected, result,
                   timeout_req, timed_out>>

Reuse ==
    /\ state = "reported" /\ connected
    /\ state' = "idle" /\ owner' = FALSE /\ allowed' = FALSE
    /\ result' = FALSE /\ timed_out' = FALSE
    /\ published_kind' = "none"
    /\ UNCHANGED <<alive, group, connected, timeout_req>>

Next ==
    \/ DrainStaleTimeout \/ Fork \/ Ready \/ Register \/ Go \/ Exit
    \/ SendTimeout \/ HandleTimeoutRunning \/ HandleTimeoutAfterExit
    \/ Abort \/ Clean \/ Publish \/ Reuse
    \/ state \in {"clean", "reported"} /\ UNCHANGED Vars
Spec == Init /\ [][Next]_Vars

RegisteredBeforeGo == allowed => owner
OwnedSession == state = "running" => owner /\ group
ReapedBeforePublish == state = "reported" => result /\ ~alive /\ ~group
UnreachableAfterDisconnect == ~connected => state \in {"aborted", "clean"}
NaturalExitNotTimedOut == (state = "exited") => ~timed_out
TimedOutImpliesFlag == (state = "timed_out") => timed_out
PublishedMatchesOutcome ==
    (state = "reported") =>
        (published_kind = IF timed_out THEN "timeout" ELSE "exit")
NoStaleTimeoutInActiveTrial ==
    (state \in {"gated", "ready", "registered"}) => ~timeout_req
=============================================================================
