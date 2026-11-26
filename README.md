# targeted-mutation-python

Targeted Mutation Testing for Python. It observes what your pytest suite compares, finds nearby boundaries that the suite cannot distinguish, and reports whether a surviving change needs a new input or a stronger assertion.

## Quick start

Install into the same environment as your project and its pytest plugins. The runner supports CPython 3.11–3.14 on macOS and Linux.

```sh
python -m pip install /path/to/targeted-mutation-python
targeted-mutation-python analyze
```

This example uses `shipping.py` and `test_shipping.py`.

```python
# shipping.py
def qualifies(price):
    return price >= 5000
```

```python
# test_shipping.py
from shipping import qualifies


def test_shipping():
    assert not qualifies(4800)
    assert qualifies(5000)
```

The suite catches both `>=` → `>` and `>=` → `<`. It still passes with a threshold of `4999`. The observed-equivalent integer thresholds are `4801…5000`.

```sh
tmtpy analyze --deterministic --verify-witnesses
```

```text
INPUT GAP shipping.py:3:12
  price >= 5000 → (price >= 4999) [observed]
  distinguishing left operand: 4999
  undistinguished interval: 4801 through 5000
  [verified] assert qualifies(4999) is False
```

If a test calls `qualifies(5000)` without checking the result, the `>=` → `>` edit produces an **assertion gap** and identifies the test where the comparison outcome changed. A verified suggestion has passed against the original and failed at the generated assertion against a physical source edit.

## Analyze a project

```sh
tmtpy analyze src/cart.py --lines src/cart.py:10-40
tmtpy analyze --full --test tests/test_cart.py -- -k 'discount or shipping'
tmtpy analyze --source-only --format json
tmtpy analyze --since origin/main --undo-changes --format sarif --output tmt.sarif
tmtpy analyze --deterministic --write-baseline tmt-baseline.json
tmtpy analyze --deterministic --baseline tmt-baseline.json
tmtpy analyze --deterministic --shard 0/4 --checkpoint tmt-0.jsonl
tmtpy analyze --list --shard 0/4 --format jsonl
```

- With no paths, source selection prefers `src/` if it exists. Test directories and normal test filenames are excluded from discovery. Explicit production paths, `--exclude GLOB` and `--exclude-rule RULE` narrow the analysis. Repeat `--lines` and `--test` to select multiple ranges or pytest nodes. Additional pytest arguments follow `--`.
- `--since REV` targets changes to the working tree since the revision, including untracked Python files. `--undo-changes` also replays individual Git change groups. When conventional test files changed, the tool checks whether those tests at `REV` killed a current survivor. Use `--no-weakened-tests` when comparing against old tests is inappropriate.
- Add `# tmt:ignore reason` on a statement or directly above it to suppress its findings. A saved baseline suppresses matching IDs. IDs use repository-relative paths, enclosing names and AST occurrences, so moving an otherwise unchanged function within its file preserves them.
- `--list` previews static edits. Adjacent threshold and margin candidates require observations. `--shard INDEX/COUNT` partitions edit IDs. Use separate checkpoint files for shards. A checkpoint binds the snapshot, interpreter, test inventory, environment and edit plan. A different identity requires a new file.
- `-j N` sets concurrent trials, and `--timeout SECONDS` bounds each pytest process. The runner defaults to one worker. All campaign workspaces are temporary.

| Profile | Mutations |
| --- | --- |
| `targeted` | Relational and equality changes, adjacent integer or finite float thresholds, and integer margins such as `a >= b - 1`. |
| `conventional` | The same static relational and equality changes, each replayed. |
| `full` | Targeted cases plus chained comparisons, arithmetic and bitwise changes, short-circuit operand removal, conditional constants, literal changes, return replacements, rounding order and selected call substitutions. |
| `source-only` | The full static catalogue via physical source edits. Useful for cross-checking compilation and runtime behavior. |

## Read the report

| Status | Evidence |
| --- | --- |
| `input-gap` | Recorded exact operands agree on the original and edited comparison. Under `--deterministic`, this can avoid a replay. |
| `assertion-gap` | A recorded operand pair distinguishes the comparison, and the mutant suite passed. |
| `source-survivor` | A selected source edit was reached and the suite passed. |
| `untested-change` | A changed group of lines was reverted and the suite passed. |
| `weakened-test` | Tests at the selected Git revision killed a mutation surviving on today's tests. |
| `killed` | A test that executed the mutation subsequently failed. |
| `unreached` | The tracked edit was not executed. Use `--show-unreached` for text output. |
| `error`, `timeout`, `unstable`, `audit-disagreement` | Available execution evidence was insufficient or inconsistent. |

Exit codes are **0** for a complete run with no unsuppressed gaps, **1** for usage, project or baseline failure, **2** for a complete run with gaps and **3** for incomplete mutation evidence. Interrupts exit **130**.

JSON and JSONL use schema version 1. Numeric threshold and margin bounds are strings or `null`. JSON includes all statuses and suppression labels. SARIF 2.1.0 emits unsuppressed gaps and incomplete results with UTF-16 source columns. Executed verdicts obey `mutants_run = killed + survived` and `survived = reported + suppressed`. Replay, audit and checkpoint counters are reported separately.

## Execution and soundness

The ordinary and instrumented baselines must agree on collection order and per-test outcomes. The comparison operator still executes in its original Python frame, with the original operands and evaluation order. Exact immutable pairs are summarized by their relation and nearest observations. The solver computes an entire interval from that summary in constant time with respect to its width. Integer operands may exceed 64 bits. Finite float thresholds are adjacent representable values.

Each trial runs in a fresh interpreter and disposable copy of the project. The default uses physical source changes. Deterministic mode can use an import overlay for comparison edits. When the runner detects a subprocess or code execution outside the monitored loader, it disables observation-based pruning and uses physical edits. Child-only activation, custom import loaders, external state, C extensions and pytest plugins that take over tracing can leave evidence incomplete. Run pytest in its normal serial mode inside each trial and use the tool's `--jobs` or `--shard` for parallelism.

`--deterministic` assumes repeatable selection, operands, test order and side effects, including all code that reaches the mutation in the instrumented interpreter. The ordinary mode replays comparison candidates. `--verify-survivors` forces their replays even with deterministic pruning enabled. `--audit` checks inferred and overlay verdicts against physical source edits. Overloaded comparisons, partial observations, mixed scalar types and NaN disable proof-based decisions. Reported distinguishing operand values can be unreachable through an application's public API. Concrete verified assertions currently cover directly callable comparison returns.

Use the tool on projects and tests you trust. Relative project writes occur in independent copies. Absolute paths, external services and descendants that change process groups are subject to the same permissions and side effects as running pytest directly. Use `--copy-exclude GLOB` to skip large generated or unrelated project artifacts. The copied project excludes common caches, virtual environments, Git metadata and symlinks that resolve outside the project.

The [benchmark](benchmarks/README.md) records wall time and matching mutation verdicts against Mutmut, pytest-gremlins and Cosmic Ray.

## Development

```sh
python -m pip install -e . ruff
python -m pytest
ruff check .
pict verification/pict/campaign.pict /e:verification/pict/campaign.seed.tsv
tla2tools -workers 1 -config verification/tla/Campaign.cfg verification/tla/Campaign.tla
```

The [design](docs/design/targeted-mutation-python.md) records the execution model and comparison criteria. Targeted Mutation Testing follows the [Rust](https://github.com/t-k/targeted-mutation), [TypeScript](https://github.com/t-k/targeted-mutation-ts) and [Go](https://github.com/t-k/targeted-mutation-go) implementations. Licensed under [Apache-2.0](LICENSE).

### Try the Linux forkserver

```sh
tmtpy analyze --deterministic --runner forkserver
```

This experimental option preloads pytest in a separate Linux process and forks a clean trial worker for each replay. The ordinary and instrumented baselines and source audits run through fresh subprocesses. The tool checks a warm baseline against fresh results before using the forkserver. Python startup customization, import conflicts, and baseline disagreement can lead to a fresh-runner fallback with a reason on stderr. JSON reports include `counts.forkserver_runs` when the forkserver runs mutations. See the [design](docs/design/forkserver.md).
