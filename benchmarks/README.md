# Python mutation tool comparison

The fixture has two `>=` expressions and two pytest tests. One assertion catches a tightened boundary and another test exercises that boundary without asserting the result. This separates wall time from comparison verdicts and the number of edits offered by each tool.

## Recorded serial run

macOS 27.2.1, arm64, CPython 3.12.13, pytest 9.2.0. Each tool ran against its own clean copy. The plain pytest suite took 0.077 s.

| Mode or tool | Wall time | Candidates | Matching conventional edits |
| --- | ---: | ---: | ---: |
| TMT deterministic | 0.842 s | 6 | 4 |
| TMT conventional | 1.040 s | 4 | 4 |
| Mutmut 3.8.1 | 0.361 s | 4 | 2 |
| pytest-gremlins 1.15.0 | 1.231 s | 10 | 4 |
| Cosmic Ray 8.9.0 | 1.852 s | 14 | 4 |

Every matched edit had the same verdict as TMT conventional. TMT deterministic inferred two additional threshold survivors without replaying them. Mutmut finished first on this suite. The fixture, distinct catalogues and single measurement limit the comparison to this run. The [recorded JSON](results/2026-11-26-macos-arm64-cpython312.json) records normalized expressions and verdicts.

## Reproduce

```sh
python -m pip install pytest==9.2.0 mutmut==3.8.1 pytest-gremlins==1.15.0 cosmic-ray==8.9.0
python benchmarks/compare.py --rounds 3 --output benchmark.json
```

The harness uses one worker, fresh project directories, a fixed Python hash seed and rotated execution order. It times full campaigns with each tool's catalogue and then matches edits by expression. Tool-specific result parsing occurs outside the timer. Cosmic Ray's measured time includes init, baseline and exec.

## Replay and comparison-probe improvements

The following measurements used one worker on the same Mac and CPython 3.12.13 for both versions. The reference was commit `d026a18`. Campaign timings are medians of three alternating runs after warmup. The probe timing is the median of five samples of 50,000 compiled comparisons.

| Workload | Reference | Optimized | Time reduction |
| --- | ---: | ---: | ---: |
| Two-comparison campaign | 0.906 s | 0.696 s | 23% |
| Campaign with a 50,000-comparison test | 0.962 s | 0.696 s | 28% |
| Integer-literal observation | 546 ns | 258 ns | 53% |

Both campaigns produced identical JSON reports, including the same six candidates and two avoided replays. A separate one-pass peer run measured 0.640 s for TMT deterministic and 0.404 s for Mutmut with their respective catalogues. The matched edits retained identical verdicts. See the [paired timings](results/2026-11-26-replay-performance.json), [peer results](results/2026-11-26-macos-arm64-cpython312-after.json) and [performance design](../docs/design/performance.md).

```sh
python benchmarks/replay_performance.py --reference d026a18 --rounds 3 --output replay.json
```

## Experimental Linux forkserver

The same implementation was run with `--runner spawn` and `--runner forkserver` under CPython 3.12.16 and pytest 9.2.0 on an arm64 Linux Podman guest. The experiment used one trial worker, a one-CPU and 384 MiB container limit, three alternating measurements and one warmup. It included all fresh baselines and, for the forkserver mode, the warm control and broker startup.

| Workload | Spawn | Forkserver | Time reduction |
| --- | ---: | ---: | ---: |
| Two-comparison campaign | 1.641 s | 1.199 s | 27% |
| Campaign with a 50,000-comparison test | 1.684 s | 1.250 s | 26% |

Reports matched after excluding the forkserver-only run counter. The timings describe the guest and the fixture used in this run. See the [recorded timings](results/2026-11-26-linux-arm64-forkserver.json).

```sh
python benchmarks/forkserver.py --rounds 3
```
