# Linux pytest forkserver

The opt-in forkserver amortizes importing pytest while retaining one disposable project copy and one interpreter per trial. Each broker preloads trusted pytest dependencies outside the project. Workers run project imports and pytest hooks after setting the project directory, arguments, streams and process session. A lane is reused across trials, with at most one broker per concurrent worker.

Run the ordinary and instrumented baselines through fresh subprocesses. Before using the forkserver, repeat the applicable baseline through a warm worker and compare inventory, outcomes, observations and audit flags. The fresh subprocess path remains available for environments with custom startup, import collisions, unavailable broker support or disagreement. Audit replays always use a fresh subprocess.

The broker owns each worker. It waits for the child to establish its session and to block on a private gate, publishes the PID, and releases the gate only after the controller registers the PID. The broker watches the controller connection and child exit. It terminates the worker process group before releasing the reserved PID, then reaps the child and publishes the status. Controller timeout and cancellation use the same process-group policy as fresh subprocesses. An infrastructure failure after authorization yields incomplete evidence, avoiding duplicate execution with external side effects.

The default remains the fresh subprocess runner. On other platforms the forkserver option is rejected. Linux tests compare full reports across the runners and verify timeout, disconnect and parallel isolation.

Only the broker signals its forked children. The controller sends timeout or disconnect requests over the control socket. The timeout path sends SIGTERM and escalates to SIGKILL while the broker still owns the unreaped PID. An exit notification releases the lane for the next job. If a worker exits before a deadline message reaches the broker, that message is discarded before accepting a new trial.

Environment checks are conservative. Executable Python startup files, startup imports from the project and a project module that shadows a broker import can trigger fallback. Pair benchmark comparisons use the same explicit Python hash seed and disable unused pytest plugin autoload.
