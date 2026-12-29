# targeted-mutation-python

[![PyPI](https://img.shields.io/pypi/v/targeted-mutation.svg)](https://pypi.org/project/targeted-mutation/)
[![Python: 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-3776AB.svg)](#quick-start)
[![CI](https://github.com/t-k/targeted-mutation-python/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Targeted mutation testing for Python and pytest (`tmtpy`)**: observes the runtime values your tests pass through comparisons, synthesizes the nearest boundary and margin bugs your suite cannot distinguish, and tells you whether each surviving edit needs a missing input or a stronger assertion. The default profile also tries realistic edits of logic, arithmetic, min/max, ordering, slices, `None` checks and exceptions, and only runs those your tests actually evaluated.

> Other languages: [Rust](https://github.com/t-k/targeted-mutation) · [JavaScript and TypeScript](https://github.com/t-k/targeted-mutation-ts) · [Go](https://github.com/t-k/targeted-mutation-go) · [Kotlin](https://github.com/t-k/targeted-mutation-kotlin) · [F\* and Pulse](https://github.com/t-k/targeted-mutation-fstar) · [Swift](https://github.com/t-k/targeted-mutation-swift) · [C](https://github.com/t-k/targeted-mutation-c)

---

## Why targeted mutation testing?

Conventional Python mutation tools (`mutmut`, `pytest-gremlins`, `cosmic-ray`) apply fixed syntactic templates (`>=` → `>`, `+` → `-`, `True` → `False`), re-run pytest across candidates, and report a flat list of `SURVIVED` mutants to diagnose by hand. That workflow leaves three structural gaps:

1. **Syntactic operator swaps miss value-level boundary and margin bugs.** Suppose `qualifies(price)` checks `price >= 5000`, and tests assert `not qualifies(4800)` and `qualifies(5000)`. Those two inputs kill both conventional operator swaps (`price > 5000` and `price < 5000`), yet `price >= 4999`—and every threshold in `4801..5000`—still passes every test. By recording exact scalar extrema when comparison probes are active, `targeted-mutation-python` computes the closed interval of undistinguished thresholds (`4801` through `5000`), IEEE-754 adjacent `float` boundaries (`math.nextafter`), and variable-RHS integer margins (`balance >= (price - 1)`) in a constant number of arithmetic operations regardless of interval width, without an SMT solver or LLM.
2. **`SURVIVED` conflates missing inputs with weak assertions.** Along the Reachability–Infection–Propagation–Reveal (RIPR) model, a surviving comparison mutant means either no test passed an input that changes the comparison (**`INPUT GAP`**) or the comparison flipped during a test and the suite still passed (**`ASSERTION GAP`**). `targeted-mutation-python` separates the two, records the pytest node ID where the comparison outcome diverged (when observed inside a test), and—with `--verify-witnesses` (`--suggest-assertions`)—runs a generated pytest check against both the original code and a physical source edit before marking it `[verified]`.
3. **Explicit determinism with sound process isolation.** Every trial runs in a fresh Python interpreter and an independent workspace snapshot. By default, comparison edits are physical source edits, and the default profile's other edits are switched in while the module is imported, without rewriting files. Opting into `--deterministic` skips comparison replays whose recorded exact operands prove identical outcomes (using a 3-bit order-class mask checked in Lean 4) and uses the in-memory import overlay for comparisons too. Overlays fall back to physical source replays when `sys.addaudithook` detects subprocess creation or uninstrumented execution of an observed project file.

![Classic Mutation Testing vs. Targeted Mutation Testing](docs/images/classic-vs-targeted.svg)

| Dimension | Conventional Python mutation tools | `targeted-mutation-python` (`tmtpy`) |
| --- | --- | --- |
| **Boundary & margin discovery** | Fixed token/literal templates | Synthesizes nearest undistinguished arbitrary-precision `int` thresholds, `math.nextafter` `float` boundaries, and variable-RHS `int` margins (`a >= (b - 1)`) from runtime extrema |
| **Survivor diagnosis** | Generic `SURVIVED` | Separates **`INPUT GAP`** (missing boundary input + interval) from **`ASSERTION GAP`** (comparison flipped in a recorded pytest test) |
| **Default operator set** | Whole catalogue, including noisy literal edits | High-signal edits only; skips message text, type annotations, string concatenation, `x + 0`, and edits that tend to make `while` loops endless; never starts pytest for code the baseline did not evaluate |
| **Verified assertions** | Manual inspection | `--verify-witnesses` / `--suggest-assertions` verifies ready-to-paste `assert ...` checks against original and mutated code |
| **Deterministic replay pruning** | Re-runs every candidate | `--deterministic` skips provably equivalent comparison replays (`[observed]`) and uses compiled import overlays |
| **Pull request review** | Changed-line filter | `--since REV --undo-changes` scopes to Git diffs, reverts modified change blocks (`UNTESTED CHANGE`), and flags **`WEAKENED TEST`** regressions |
| **Workspace & process safety** | In-place edits or shared workers | Isolated snapshots (CoW where available), process-group cleanup, and an optional guarded Linux `forkserver` |
| **Dependencies** | Tool-specific runners / plugins | `pytest>=8,<10` only; **no AI, no SMT solver, no native extension build** |

---

## Quick start

### Requirements & install

- **CPython 3.11–3.14** on **Linux or macOS** (POSIX process groups are required).
- **`pytest` (`>=8,<10`)** installed in the same Python environment as the target project and its test dependencies.
- Install the `targeted-mutation` package (providing `tmtpy`, `targeted-mutation-python`, and `targeted-mutation` entry points) into your project's virtual environment:

```sh
python -m pip install targeted-mutation
```

> **Security note:** Like `pytest`, `tmtpy` imports and executes target project and test code with your user permissions. Run it only on code you trust. Mutation trials execute inside temporary snapshots rather than modifying your working tree in place (only explicit `--output`, `--write-baseline`, and `--checkpoint` paths are written on the host). Note that a mutation can alter conditional guards or endpoint configuration (for example, `if cfg.endpoint:`), causing tests to attempt connecting to real external services if live credentials or network access are present—use dummy credentials and network isolation when testing code that talks to external services.

### 1. Find a missing boundary input (`INPUT GAP`)

Create a small project with `pyproject.toml`, `src/shipping.py`, and `test_shipping.py`:

```toml
# pyproject.toml
[tool.pytest.ini_options]
pythonpath = ["src"]
```

```python
# src/shipping.py
def qualifies(price):
    return price >= 5000

def discount(cents, pct):
    return (cents * pct) // 100
```

```python
# test_shipping.py
from shipping import discount, qualifies

def test_qualifies():
    assert not qualifies(4800)
    assert qualifies(5000)

def test_discount():
    assert discount(200, 15) == 30
```

First verify that ordinary pytest passes, then check the comparison on line 2:

```sh
python -m pytest -q
```

```text
$ tmtpy analyze --deterministic --verify-witnesses --lines src/shipping.py:2
INPUT GAP src/shipping.py:2:12
  price >= 5000 → (price >= 4999) [observed]
  distinguishing left operand: 4999
  undistinguished interval: 4801 through 5000
  [verified] assert qualifies(4999) is False
1 sites, 2 tests, 2 killed, 1 survived, 1 replays avoided, 0 incomplete
$ echo $?
2
```

`(price > 5000)` and `(price < 5000)` were killed (`2 killed`), while `(price >= 4999)` needed zero test replays (`1 replays avoided`) because the recorded operands (`4800` and `5000`) prove identical outcomes across `4801` through `5000`. With `--verify-witnesses`, `assert qualifies(4999) is False` passed on the original source and failed at that assertion on the physical source edit. Adding `assert not qualifies(4999)` to `test_qualifies` closes every integer threshold gap on that comparison and exits `0`.

### 2. Pinpoint a weak test (`ASSERTION GAP`)

Now suppose `test_qualifies` checks `assert not qualifies(4800)` and `assert not qualifies(4999)`, and calls `qualifies(5000)` without asserting its return value. `tmtpy` separates that weak assertion from a missing input, reports the pytest node where the comparison outcome flipped, and verifies the missing check:

```text
$ tmtpy analyze --deterministic --suggest-assertions --lines src/shipping.py:2
ASSERTION GAP src/shipping.py:2:12
  price >= 5000 → (price > 5000) [replayed]
  observed in test_shipping.py::test_qualifies
  [verified] assert qualifies(5000) is True
1 sites, 2 tests, 1 killed, 1 survived, 0 replays avoided, 0 incomplete
```

### 3. Catch arithmetic, logic and other bugs

The default profile is not limited to comparisons. After restoring `assert qualifies(5000)`, line 5 shows that `discount(200, 15) == 30` cannot tell integer division from float division (`30.0 == 30` in Python), or notice the truncation when dividing before multiplying (`(200 // 100) * 15 == 30`):

```text
$ tmtpy analyze --lines src/shipping.py:5
SOURCE SURVIVOR src/shipping.py:5:12
  (cents * pct) // 100 → (cents * pct / 100) [replayed]
SOURCE SURVIVOR src/shipping.py:5:12
  (cents * pct) // 100 → (cents // 100 * pct) [replayed]
2 sites, 2 tests, 3 killed, 2 survived, 0 replays avoided, 0 incomplete
```

Adding `assert discount(250, 15) == 37` kills both. `--full` tries the remaining catalogue as well, such as shifted literals (`3000 // 99 == 30`) and replaced return values: more trials, and more findings that need judgement. To look at comparisons only, see [Narrowing the default profile](#narrowing-the-default-profile).

---

## Understanding findings, exit codes & reports

### Finding statuses

| Text label | JSON `status` | Meaning | What to do |
| --- | --- | --- | --- |
| **`INPUT GAP`** | `input-gap` | Recorded exact operands agree on both the original and mutated comparison (either inferred via `[observed]` under `--deterministic` or confirmed by replay). Reports `distinguishing_input` and `threshold_interval` when derivable. | Add a test with the distinguishing operand or margin (pass `--verify-survivors` to force a replay under `--deterministic`). |
| **`ASSERTION GAP`** | `assertion-gap` | A recorded operand pair flipped the comparison outcome (reporting `test` when observed inside a pytest item), yet the mutated test suite passed. | Strengthen assertions in the reported pytest node (use `--suggest-assertions` / `--verify-witnesses`). |
| **`SOURCE SURVIVOR`** | `source-survivor` | An edit executed and passed the test suite without exact comparison proof (for non-probe AST rules, `--source-only` edits, or comparisons whose observations were marked `unknown`). | Add a test that exercises and asserts the mutated expression's behavior. |
| **`UNTESTED CHANGE`** | `untested-change` | With `--since REV --undo-changes`, reverting a modified block in an existing tracked Python file back to `REV` was reached and still passed the suite. | Add a regression test that fails against the pre-change code, or suppress intentional refactorings with `# tmt:ignore`. |
| **`WEAKENED TEST`** | `weakened-test` | With `--since REV`, conventional test files changed since `REV` let an unsuppressed mutation survive (or go unreached) that the restored `REV` tests killed on current production code. | Restore the lost assertion coverage from `REV` (or pass `--no-weakened-tests` when old tests no longer apply). |
| **`KILLED`** | `killed` | A test that activated the mutation subsequently failed (included in JSON/JSONL; omitted from text and SARIF). | None—your suite caught the mutation. |
| **`UNREACHED`** | `unreached` | No selected test executed the tracked edit (hidden in text unless `--show-unreached` is passed). | Add test coverage reaching that code path. |
| **`ERROR` / `TIMEOUT` / `UNSTABLE` / `AUDIT DISAGREEMENT` / `WITNESS ERROR`** | `error`, `timeout`, `unstable`, `audit-disagreement`, `witness-error` *(plus reserved `not-evaluated`)* | Execution could not establish a sound verdict (e.g., unrelated test failure without activation, per-trial timeout, nondeterministic test inventory/failure on an unchanged comparison, `--audit` mismatch, or witness runner failure). Increments `incomplete` and exits `3` even when inline-suppressed, and is always shown in text and SARIF. | Fix test nondeterminism, raise `--timeout`, or inspect `detail`. |

Each result carries an `evidence` tag (`[...]` in text):
- `observed` — decided from the instrumented baseline without a trial: under `--deterministic`, exact recorded operands prove identical comparison outcomes; in the default profile, the baseline never evaluated the expression (`unreached`).
- `replayed` — executed through the in-memory import overlay (non-comparison edits of the default profile, and comparison edits under `--deterministic`).
- `source-replay` — executed against a physical source rewrite in an isolated snapshot.
- `previous-tests` — compared against conventional test files restored from `--since REV`.
- `static` — listed statically via `--list` without running pytest.

### Exit codes & accounting identities

| Exit code | Meaning |
| ---: | --- |
| **`0`** | Complete run with zero unsuppressed gaps, or with gaps under `--no-fail-on-gaps` (also `--help`, `version`, and `--list`) |
| **`1`** | Invalid CLI arguments or project configuration, `--id` matching no candidate, missing/broken `--baseline` or mismatched `--checkpoint`, or failing/inconsistent pytest baseline |
| **`2`** | Complete run (`incomplete == 0`) with at least one unsuppressed gap (`input-gap`, `assertion-gap`, `source-survivor`, `untested-change`, `weakened-test`); disable with `--no-fail-on-gaps` |
| **`3`** | Incomplete run (`incomplete > 0`); `--write-baseline` does not overwrite the baseline file |
| **`130`** | Interrupted by `SIGINT` or `SIGTERM` (worker process groups are terminated and reaped; completed verdicts plus remaining `not-evaluated` entries are written with `"incomplete": true` and `"interrupted": true` in JSON/JSONL, and `--write-baseline` is skipped). Note: when running under a version-manager shim or wrapper (`pyenv`, `asdf`, `mise`, `uv run`, `poetry run`) with `timeout -s TERM`, the wrapper may exit before the underlying Python process finishes flushing partial output—invoke the virtualenv binary directly (e.g. `.venv/bin/tmtpy` or `.venv/bin/python -m targeted_mutation_python`) when callers inspect `--output` immediately on exit |

Every JSON report (`--format json`) and JSONL `summary` row (`--format jsonl`) satisfies two exact accounting identities:
- `counts.mutants_run == counts.killed + counts.survived`
- `counts.survived == counts.survivor_breakdown.reported + counts.survivor_breakdown.suppressed`

Execution work is tracked separately in `counts.mutation_replays` (overlay runs), `counts.source_runs` (physical runs), `counts.avoided` (pruned `input-gap`s), `counts.audit_runs`, `counts.resumed` (checkpoint hits), and—when active—`counts.forkserver_runs`.

### Formats, suppressions & stable IDs

- **Terminal safety (`text`):** Strips 7-bit/8-bit ANSI escape sequences, C0/C1 control characters, Unicode BiDi overrides, and embedded newlines from untrusted project strings on `stdout` and `stderr`, while leaving string fields unstripped in `json`, `jsonl`, and `sarif`.
- **Versioned JSON & JSONL (`schema: 1`):** `capabilities.tool_version` in JSON reports and JSONL summary rows matches `tmtpy --version`, including when running from source without package metadata. `threshold_interval` bounds and `distinguishing_input` are serialized as base-10/decimal strings (or `null` when unbounded) so arbitrary-precision Python integers beyond 64 bits never lose precision. `operands` preserves exact type tags (`int` hex, `bytes` hex, `float`, `str`).
- **SARIF 2.1.0 (`sarif`):** Emits unsuppressed gaps (`warning`) and unsuppressed incomplete verdicts (`error`) with `%SRCROOT%`-relative URIs, UTF-16 `startColumn`/`endColumn` offsets, `invocations[].executionSuccessful` (`false` for incomplete, interrupted, and failed runs such as `--fail-on-empty`; `true` for exit code `0` empty runs), the reason for an empty run in `invocations[].toolExecutionNotifications` (`error` when the run fails, otherwise `note`), and `partialFingerprints["targetedMutationId/v1"]`.
- **Inline suppressions (`# tmt:ignore` / `# pragma: no mutate`):** Add `# tmt:ignore [reason]`, rule-scoped `# tmt:ignore[rule1, rule2] [reason]`, mutation-scoped `# tmt:ignore[rule:mutation] [reason]` (supporting natural diff aliases such as `arithmetic-operator:-`, `augassign-operator:-=`, `boolean-operator:or`, `unary-operator:+` / `remove-not`, `call-substitution:math.floor` / `floor`, and `comparison-operator:is not None` / `!= None`), column-scoped `# tmt:ignore[rule@col] [reason]`, or Mutmut-compatible `# pragma: no mutate` on a line intersecting a candidate's AST span or on standalone comment line(s) immediately above its first line (when auto-formatters such as `ruff format` or `black` move trailing comments across wrapped lines, prefer a standalone comment line immediately above the target expression). In multi-line `and`/`or` expressions, placing `# tmt:ignore[boolean-operand]` on a specific operand's line after the first line suppresses only dropping that operand without hiding killable sibling operands. Unknown rules (with `did you mean` suggestions), unmatched directives (with `available on line N:` candidate selectors), redundant ignores pointing only to excluded rules (`Redundant tmt:ignore[...] already excluded`), and inline ignores that also match `killed` mutations emit advisory warnings on `stderr` (and record `counts.suppressed_killed`). Suppressed gaps record `"suppression"` (`"<reason>"`, `"pragma: no mutate"`, `"inline directive"`, `"baseline"`, or `"baseline: <reason>"`), increment `survivor_breakdown.suppressed`, and do not trigger exit code `2`.
- **Likely-equivalent annotations:** Near-equivalent boundary patterns (such as zero-difference `if a <= b: return 0; return a - b`, zero-clamp `0 if x <= 0 else x`, and `math.floor`/`math.ceil` on non-constant `* 0.5` / `/ 2` expressions) are never silently auto-excluded; instead, surviving gaps carry a `likely_equivalent` note (with counterexample when applicable), a distinct `likely_equivalent` tally in text/Markdown/JSON summaries, and a copy-pasteable `# tmt:ignore[rule@col:form]` hint. By default they still exit `2`; pass `--ignore-likely-equivalent` to exclude them from the exit-code gate only (never ignores `weakened-test`).
- **Move-resilient IDs:** Candidate IDs hash `(repo_relative_path, enclosing_scope, normalized_ast, occurrence_in_scope, rule, replacement)`, so adding lines or moving an unchanged function within its file preserves `--baseline` and `--shard` assignments.

---

## Mutation profiles & operator catalogue

### Profiles (`--mutators`)

| Profile | Shorthand | What runs |
| --- | --- | --- |
| **`targeted`** *(default)* | *(none)* | Instruments standalone `<`, `<=`, `>`, `>=`, `==`, `!=` comparisons; evaluates boundary and negation swaps plus observation-synthesized `int`/`float` thresholds and variable-RHS `int` margins. Adds the high-signal part of the catalogue below: logic, arithmetic, min/max, ordering, slices, membership, `None` checks, fallbacks and exceptions. These edits run through the import overlay, and only where the baseline evaluated the expression. |
| **`conventional`** | `--conventional` | Runs the static boundary and negation swaps on standalone comparisons without threshold/margin synthesis and without `--deterministic` pruning. |
| **`full`** | `--full` | Combines `targeted` with the complete Python AST source mutation catalogue below, so it contains every default edit under the same ID. Non-comparison edits rewrite the source for each trial. Under `--deterministic`, observation pruning also reuses recorded evidence for comparison literal edits (`integer-step`, `float-step`, `string-literal`, signed numeric literals), side-effect-free constant conditions (`condition-constant`), short-circuiting `and`/`or` expressions (`boolean-operand`, `boolean-operator`), chained comparisons, and exact-`int` arithmetic/unary operations directly inside comparisons—keeping all `--full` mutant IDs intact. |
| **`source-only`** | `--source-only` | Evaluates the complete static AST mutation catalogue exclusively through isolated physical source edits without an instrumented probe baseline. |

### Narrowing the default profile

`--rule` keeps only the named rules, and `--exclude-rule` then removes rules from what is left. Both are repeatable and also work with the other profiles; naming a rule that the selected profile cannot produce is an error.

```sh
# Comparisons only, including observed thresholds and margins
tmtpy analyze --rule comparison-operator --rule comparison-threshold --rule comparison-margin

# Everything in the default profile except arithmetic
tmtpy analyze --exclude-rule arithmetic-operator --exclude-rule augassign-operator
```

The first command is close to the default profile of version 0.12 and earlier, but also covers `in`, `is` and chained comparisons. `--conventional` leaves those out, together with thresholds and margins. If an existing CI gate now reports more gaps, either narrow it this way or record the new gaps once with `--write-baseline`; IDs of earlier findings have not changed.

### What the default profile leaves out

These edits run only with `--full` or `--source-only`:

- text and structure: arithmetic on strings, lists and other values that are evidently not numbers, arithmetic between constants, and anything inside exception, assertion, warning or log messages and type annotations;
- edits that cannot change the value (`x + 0`, `x ** 1`), or sorting for a built-in consumer that ignores order (`set`, `frozenset`, `len` and `bool`, as in `set(sorted(x))`; not `min`, `max` or `sum`, whose results can depend on the order of floats). `--full` reports them with a `likely_equivalent` note;
- edits that tend to make a `while` loop endless: its condition, except for making it stricter, updates of the names in its condition, conditions that leave it, and `raise` inside it;
- the condition of a top-level `if __name__ == "__main__":`, which no profile mutates.

### Rule catalogue (for reports, `--rule <RULE>` & `--exclude-rule <RULE>`)

"all" includes `conventional`. Rows that list `targeted` describe the part that it runs where it differs from `full`.

| Rule name | Profile | Generated mutations |
| --- | --- | --- |
| `comparison-operator` | all | Standalone `<` ↔ `<=`, `>` ↔ `>=`, and negation (`<` ↔ `>=`, `<=` ↔ `>`, `==` ↔ `!=`). Top-level `if __name__ == "__main__":` (and `"__main__" == __name__`) guard conditions are automatically skipped across all profiles while their bodies and `else` blocks remain mutated. All profiles but `conventional` add `in` ↔ `not in`, `is` ↔ `is not` (such as `is None` ↔ `is not None`), and per-operator edits inside chained comparisons (`a < x <= b`); `full` and `source-only` add all remaining ordered replacements. |
| `comparison-threshold` | `targeted`, `full` | Nearest undistinguished constant-RHS threshold: `n - 1` / `n + 1` for `int`, or adjacent IEEE-754 finite float via `math.nextafter` for `float`. |
| `comparison-margin` | `targeted`, `full` | Nearest undistinguished variable-RHS integer margin: `a >= (b - 1)` / `a >= (b + 1)` when observed exact integers leave unit slack. |
| `arithmetic-operator` | `targeted`, `full`, `source-only` | `+` ↔ `-`; `*` → `/`, `//`; `/` → `*`, `//`; `//` → `/`, `*`; `%` → `*`; `**` → `*`; `@` → `*`; `&` / `\|` / `^` swaps; `<<` ↔ `>>`. `targeted` leaves out the bitwise operators, `<<`, `>>`, `@`, and `*` → `//`. |
| `augassign-operator` | `targeted`, `full`, `source-only` | Compound assignments (`+=` ↔ `-=`, `*=` → `/=`, `//=`, `/=` → `*=`, `//=`, `//=` → `/=`, `*=`, `%=` → `*=`, `&=`/`\|=`/`^=`, `<<=` ↔ `>>=`). `targeted`: the same operators as `arithmetic-operator`. |
| `statement-delete` | `full`, `source-only` | Replaces standalone non-docstring expression statements and augmented assignments inside functions, branches, and loops with `pass`. |
| `rounding-order` | `targeted`, `full`, `source-only` | `(a * b) / c` → `((a / c) * b)`, `((b / c) * a)` (and the same for floor division `//`). `targeted`: `//` only, because true division only changes the last bits. |
| `boolean-operator` | `targeted`, `full`, `source-only` | `and` ↔ `or`. |
| `boolean-operand` | `targeted`, `full`, `source-only` | Drops each individual operand in an `and` / `or` expression (`a and b` → `a`, `b`). |
| `unary-operator` | `targeted`, `full`, `source-only` | Removes `not x` → `x` and `~x` → `x`; swaps unary `+x` ↔ `-x`. `targeted`: `not`, `-x` for a value that is not a literal, and the step of `[::-1]`. |
| `condition-constant` | `full`, `source-only` | Replaces `if` and conditional expression (`a if cond else b`) conditions with `True` and `False`, and `while` conditions with `False`. |
| `integer-step` | `targeted`, `full`, `source-only` | Replaces `int` literals (excluding `bool`) with `n - 1` and `n + 1`. `targeted`: only literals in slice bounds (`x[1:]` → `x[2:]`). |
| `float-step` | `full`, `source-only` | Replaces `float` literals with `x - 1.0` and `x + 1.0`. |
| `boolean-literal` | `full`, `source-only` | Swaps `True` ↔ `False`. |
| `string-literal` | `full`, `source-only` | Replaces non-empty `str`/`bytes` literals with `""`/`b""` and empty literals with `"mutated"`/`b"mutated"` (standalone expression docstrings, f-strings, match patterns, and type annotations are excluded). |
| `return-value` | `full`, `source-only` | Replaces `return expr` values with `None`, `True`, `False`, and `0`. |
| `call-substitution` | `targeted`, `full`, `source-only` | Swaps calls matching these function or attribute names: `min` ↔ `max`, `all` ↔ `any`, `ceil` ↔ `floor`, `startswith` ↔ `endswith`, `lstrip` ↔ `rstrip`, `find` ↔ `rfind`, `index` ↔ `rindex`. `targeted`: `min`/`max`, `all`/`any` and `ceil`/`floor`. |
| `condition-negation` | `targeted`, `full`, `source-only` | Negates the condition of `if`, `a if c else b` and comprehension filters when it is a plain value or call (`if x:` → `if not x:`). |
| `sort-order` | `targeted`, `full`, `source-only` | Reverses `sorted(x)`, `x.sort()` and `reversed(x)`. |
| `slice-boundary` | `targeted`, `full`, `source-only` | Moves a computed slice bound by one (`x[:n]` → `x[:n - 1]`, `x[:n + 1]`; `x[n:]` → `x[n + 1:]`). |
| `fallback-removal` | `targeted`, `full`, `source-only` | Drops the fallback of `d.get(k, v)`, `d.pop(k, v)`, `getattr(o, n, v)`, `next(i, v)` and `os.getenv(k, v)`. |
| `exception-raise` | `targeted`, `full`, `source-only` | Replaces a `raise` statement with `pass`. |
| `exception-handler` | `targeted`, `full`, `source-only` | Stops an `except` clause from catching each of its types: `except (A, B):` → `except (B,):`, `except A:` → `except ():`. |
| `none-truthiness` | `full`, `source-only` | Exchanges a `None` check in a condition for truthiness (`if x is not None:` → `if x:`), which differs for `0`, `""` and empty containers. |
| `git-revert` | `--undo-changes` | Reverts each `SequenceMatcher` diff block in selected modified tracked files back to `--since REV` to detect `UNTESTED CHANGE`. |

---

## CLI workflows & option reference

### Common recipes

```sh
# Fast local boundary & assertion check with verified pytest suggestions
tmtpy analyze --deterministic --verify-witnesses

# Narrow to specific files, line ranges, test nodes, and extra pytest arguments after --
tmtpy analyze src/cart.py --lines src/cart.py:10-40 --test tests/test_cart.py -- -k "discount or shipping"

# Minimal CI setup: record a baseline once, then gate PRs with a compact Markdown summary and fail-on-empty guard
# (--no-fail-on-gaps lets the recording run exit 0 when it finds gaps; the baseline file is written either way)
tmtpy analyze --deterministic --write-baseline .tmt-baseline.json --no-fail-on-gaps
tmtpy analyze --deterministic --baseline .tmt-baseline.json --fail-on-empty --format markdown --markdown-summary --output tmt-summary.md

# Pull request gate: changed lines + untracked files, change-block reversion, weakened-test check, and SARIF output
tmtpy analyze --since "$(git merge-base origin/main HEAD)" --undo-changes --format sarif --output tmt.sarif

# Incremental adoption: record current gaps once, then block only new gaps in CI
tmtpy analyze --deterministic --write-baseline .tmt-baseline.json
tmtpy analyze --deterministic --baseline .tmt-baseline.json

# Two-stage unit -> E2E workflow: skip mutations already killed by fast unit tests
# (Note: skipping unit-killed mutations checks whether at least one layer catches each bug;
# add --sample-prior-killed N to independently re-verify N unit-killed mutations in E2E)
tmtpy analyze --test tests/unit --format json --output unit-report.json
tmtpy analyze --test tests/e2e --skip-killed-from unit-report.json --sample-prior-killed 5 --checkpoint .tmt-e2e.jsonl

# 4-way CI sharding with per-shard crash-recoverable checkpoint journals
tmtpy analyze --full --shard 0/4 --checkpoint .tmt-shard-0.jsonl --format jsonl
tmtpy analyze --full --list --shard 0/4 --format json

# Cross-check pruned and overlay verdicts against independent physical source edits
tmtpy analyze --deterministic --audit

# Experimental Linux pytest forkserver (preloads pytest in a guarded broker per worker lane)
tmtpy analyze --deterministic --runner forkserver -j 4

# Markdown summary report (or compact collapsible PR summary) and pytest TODO test skeleton generation
tmtpy analyze --format markdown --emit-todos tests/test_tmt_todos.py
tmtpy analyze --markdown-summary

# Inspect a single mutation by full ID, unique prefix, or path:line[:col] from a JSON/JSONL report or piped stdin
tmtpy explain a1b2c3d4 --from report.json
tmtpy explain src/shipping.py:2:12 --from report.json
tmtpy analyze --format json | tmtpy explain a1b2c3d4
```

### Script-style tests (no pytest test files)

`tmtpy` runs pytest inside each trial, because comparison operands, activation, and per-test attribution are recorded in-process. Suites written as plain functions called from a script (for example a differential oracle whose `verify_*` functions raise `AssertionError`) do not need a separate test command: let pytest collect those functions directly, and each one becomes a node ID with full threshold synthesis and `INPUT GAP` / `ASSERTION GAP` classification. When the baseline runs no tests at all (pytest exit code `5` without any `deselected` tests), `tmtpy` prints a `hint:` line (`error.hint` in JSON) pointing here.

```sh
# Argument-free verify_* functions in tools/oracle.py: collect them with pytest ini overrides
# (the script's `if __name__ == "__main__":` block does not run on import; returned counts only raise a pytest warning)
tmtpy analyze src/pkg --test tools/oracle.py -- -o python_files=oracle.py -o 'python_functions=verify_*'

# Script dependencies that live outside the project environment (e.g. `uv run --with ... python3 tools/oracle.py`):
# run tmtpy in that same environment so the oracle's imports resolve inside every trial
uv run --no-project --with tiktoken==0.14.0 --with targeted-mutation \
  tmtpy analyze src/pkg --test tools/oracle.py -- -o python_files=oracle.py -o 'python_functions=verify_*'
```

Functions that take arguments (shared fixtures such as a prebuilt vocabulary map) need a thin wrapper so pytest can supply them; parametrizing over the function names keeps one node ID per oracle function:

```python
# tests/test_oracle.py (tests/conftest.py puts tools/ on sys.path)
import inspect

import pytest

import oracle


@pytest.fixture(scope="session")
def ptok_map():
    return oracle.ensure_vocab_images()


@pytest.mark.parametrize("name", ["verify_encoding_all", "verify_hf_models", "verify_ascii_pretok"])
def test_oracle(name, request):
    function = getattr(oracle, name)
    parameters = inspect.signature(function).parameters.values()
    # Every parameter without a default needs a fixture of the same name; defaulted ones keep their defaults.
    function(**{p.name: request.getfixturevalue(p.name) for p in parameters if p.default is inspect.Parameter.empty})
```

Run it with `tmtpy analyze src/pkg --test tests/test_oracle.py`. A black-box `--test-cmd` mode is intentionally not offered: a command that starts its own interpreter cannot report comparison operands or per-test activation back to `tmtpy`, so every survivor would degrade to an unclassified source replay.

Oracles that run a built CLI or read built data from the package `build/` (or `dist/`) directory need those files in the trial snapshot, which omits `build/` and `dist/` by default. Copy back only what the tests use, e.g. `--copy-include build/mycli --copy-include build/vocab`. When the baseline fails on a path that exists in your tree but not in the snapshot, the error carries a `hint:` naming the path and the `--copy-include` to add (`error.snapshot_missing` in JSON), and the first failure lists the exception (`E   …` lines, `first_failure.exception` in JSON) before the traceback so long tracebacks cannot hide it.

### Option reference (`tmtpy analyze [options] [paths...] [-- pytest_args...]`)

#### Target & Scope

| Option | Default | Description |
| --- | --- | --- |
| `[paths...]` | `src` if present, else `.` | Python files or directories relative to `--root` (test directories, `conftest.py`, `test_*.py`, `*_test.py`, and symlinks are skipped during directory walks). An empty string here or in `--exclude`, `--copy-exclude`, `--copy-include`, or `--test` exits with code `1` |
| `--root <DIR>` | current directory | Target pytest project root |
| `--lines <PATH:FIRST[-LAST]>` | — | Restrict mutations to specific 1-based line ranges (repeatable; intersects `--since`; exits with code `1` if any specified path is non-`.py` or does not match a selected source file after `[paths...]` and `--exclude` filtering) |
| `--since <REV>` | — | Restrict mutations to lines changed since Git `<REV>` plus untracked `.py` files, and check modified conventional test files (`test*/`, `test_*.py`, `*_test.py`, `conftest.py`) for `WEAKENED TEST`. An empty `<REV>`, such as an unset CI variable, exits with code `1` instead of analyzing everything |
| `--undo-changes` | `false` | Also revert diff blocks in selected modified tracked Python files back to `--since` (requires `--since`; newly added or deleted files are not reverted) |
| `--no-weakened-tests` | `false` | Skip replaying current gaps against test files restored from `--since` |
| `--exclude <GLOB>` | — | Exclude matching repository-relative source paths from discovery (repeatable) |
| `--copy-exclude <GLOB>` | — | Exclude matching files or directories when snapshotting the project workspace (repeatable). Symlink loops, FIFOs, sockets, device files, and unreadable files or directories are skipped automatically and listed in `snapshot_excluded` |
| `--copy-include <GLOB>` | — | Override automatic package `build/` and `dist/`, Cargo `target/`, and `.hypothesis` snapshot exclusions for matching repository-relative paths or globs, e.g. `--copy-include build/mycli --copy-include 'build/lib/*.so'` copies only those entries (repeatable; does not override `--copy-exclude` or other default omits such as `.git` and `.venv`) |

#### Profiles & Filtering

| Option | Default | Description |
| --- | --- | --- |
| `--mutators <PROFILE>` | `targeted` | Select `targeted`, `conventional`, `full`, or `source-only` |
| `--full` / `--source-only` / `--conventional` | — | Shorthand flags for `--mutators` (mutually exclusive) |
| `--rule <RULE>` | — | Evaluate only the named rule (repeatable; combined with `--exclude-rule`, which is applied afterwards). An unknown rule, or one that the selected profile cannot produce, exits with code `1` |
| `--exclude-rule <RULE>` | — | Exclude a specific rule name from evaluation (repeatable; validated against known rules at startup; also accepts `string-literal:messages` to skip `str`/`bytes` literals inside `raise`, `assert` messages, `warnings.warn`, logger messages, and `extra={...}` structured log keys) |
| `--id <ID>` | — | Evaluate only the specified mutation ID(s) (repeatable; useful for re-checking a single finding from JSON output). Exits with code `1` when no candidate matches. When previous tests are incompatible with changed code, explicitly selected unchanged candidates run against the current suite |
| `--list` | `false` | List static mutation candidates without running pytest (observation-synthesized thresholds/margins require a live run) |
| `--fail-on-empty` | `false` | Exit with code `1` when no sites, candidates, or reached mutations are evaluated (recommended for strict CI gates) |

#### Execution, Determinism & Verification

| Option | Default | Description |
| --- | --- | --- |
| `--test <SELECTOR>` | — | Pytest file path or node ID passed to baseline and mutation trials (repeatable; additional raw pytest flags follow `--`, while witness verification runs its own synthetic test file). Absolute paths inside the project in raw pytest flags (`--junitxml=PATH`, `--ignore PATH`, `--deselect PATH::node`, `-c PATH`, …) are rewritten to the trial snapshot, so reports such as `--junitxml` land in the throw-away snapshot rather than your tree; paths outside the project are passed through. For plugin options that take a path (for example `--alluredir`), write the value as `--opt=PATH` so it is not mistaken for a test selector |
| `-j, --jobs <N>` | `1` | Concurrent mutation trial workers. An external pytest `--basetemp` shared across snapshots forces one worker, including for previous-test comparisons. Project-local temporary paths are isolated per trial. Witness verification always requests its own snapshot-local temporary directory, overriding any shared path in `PYTEST_ADDOPTS` |
| `--timeout <SECONDS>` | adaptive (`max(5s, 5s + 5×baseline)`) | Per-trial process wall-clock timeout in seconds (does not override per-test plugin timeouts such as `pytest-timeout`; on timeout, reports the currently running test and completed test count in `detail`) |
| `--baseline-timeout <SECONDS>` | `--timeout` if set, else `300` | Timeout for the ordinary and instrumented pytest baseline runs (on timeout, reports the currently running test and slowest completed test files; on instrumented mismatch, reports test differences, wall-clock elapsed vs timeout timing, and a hint when node IDs appear to contain run-specific values such as UUIDs, memory addresses, or timestamps—use stable `@pytest.mark.parametrize(..., ids=...)` names) |
| `--kill-grace <SECONDS>` | `2.0` | Seconds to wait after `SIGTERM` before sending `SIGKILL` on timeout (`0` sends `SIGKILL` immediately). JSON/JSONL `counts` always reports `graceful_timeouts` and `forced_kills` (including `0`) so you can distinguish zero timeouts from older builds and tune `--kill-grace` (note: Python tests using external containers or fixtures only run cleanup during the grace window if they handle `SIGTERM`) |
| `--after-abnormal-exit <COMMAND>` | — | Shell command (or string / string-list under `[tool.tmt].after_abnormal_exit`) run serially in `--root` after any timed-out or crashed trial (`TMT_ABNORMAL_EXIT_REASON`, `TMT_ABNORMAL_EXIT_STATUS`); skipped on `SIGINT`/`SIGTERM` cancellation, and CLI changes to this option do not invalidate `--checkpoint` identity (editing `pyproject.toml` still changes the snapshot hash). Note: when reaping leaked testcontainers mid-campaign, session labels tied to the parent `tmtpy` process remain "alive" until the whole run ends—label containers with the test worker PID and start time instead |
| `--after-failed-trial <COMMAND>` | — | Shell command (or string / string-list under `[tool.tmt].after_failed_trial`) run serially in `--root` after any failed (`pytest` non-zero), timed-out, or crashed mutation trial (`TMT_FAILED_TRIAL_REASON`, `TMT_FAILED_TRIAL_STATUS`; not run for baseline failures or `SIGINT`/`SIGTERM` cancellation, and included in `--checkpoint` identity). New launches and results from concurrent trials wait for the hook. On failure, unfinished peers and unstarted trials become `error` and are never checkpointed. A completed verdict that triggered the hook remains reusable, unless it still needs a retry or audit. Interrupting the hook discards its own trial too. Tests that mutate shared external state (such as a live database) should either be idempotent or run with `-j 1 --after-failed-trial` to reset state between trials |
| `--runner <spawn\|forkserver>` | `spawn` | Trial process backend (`forkserver` is experimental and supported on Linux only) |
| `--deterministic` | `false` | Enable observation-based replay pruning for equivalent comparisons and in-memory import overlays. Replays retain the full user-selected suite in order, adding `-x` unless the CLI, ini addopts or `PYTEST_ADDOPTS` already specifies fail-fast behavior (including `--maxfail=0`). A test that never covers the edit may still initialize shared state |
| `--verify-survivors` | `false` | Replay comparison edits even when `--deterministic` observations predict survival |
| `--audit` | `false` | Re-run pruned and overlay verdicts against independent physical source edits and report mismatches as `audit-disagreement` |
| `--verify-witnesses`, `--suggest-assertions` | `false` | Verify synthesized pytest assertions against both the original snapshot and physical source mutants |
| `--trace-subprocesses` | `false` | Inject a temporary `sitecustomize.py` hook on `PYTHONPATH` during physical replays to observe mutation activation inside Python child subprocesses (when all spawned direct Python children are traced without untraced grandchildren and none activate the mutation, passing trials classify as `unreached` instead of `error`) |
| `--timeout-as-killed` | `false` | Treat trials that time out **after** activating the mutation as `killed` (`evidence: "timeout"`, counted in `killed_by_timeout`) instead of `timeout`/`incomplete`; timeouts before mutation activation still report `timeout` (exit `3`) |

#### Output, Baselines, Sharding & Checkpoints

| Option | Default | Description |
| --- | --- | --- |
| `--format <FMT>` | `text` | Report format: `text`, `json`, `jsonl`, `sarif`, or `markdown` (text and Markdown include the full stable mutation ID for `tmtpy explain`) |
| `--markdown-summary` | `false` | Render compact PR-friendly Markdown using collapsible `<details>` sections for files and findings (implies `--format markdown`; conflicts with other explicit `--format` values) |
| `--emit-todos <FILE>` | — | Atomically create a new pytest `@pytest.mark.skip(reason="TODO: ...")` skeleton file for unreported surviving gaps (refuses to overwrite existing files or symlinks; skips creating the file when there are 0 gaps) |
| `--output <FILE>` | `stdout` | Write the rendered report atomically to `<FILE>` |
| `--baseline-log <FILE>` | — | Atomically write the full baseline pytest log to `<FILE>` (useful when many tests fail and stderr output is truncated) |
| `--show-unreached` | `false` | Include `UNREACHED` edits in `text` output |
| `--baseline <FILE>` | — | Suppress known finding IDs recorded in `<FILE>` (accepts both legacy string IDs and structured entries with optional `"reason"`) |
| `--skip-killed-from <FILE>` | — | Skip mutation IDs already marked `killed` in a prior `--format json` or `--format jsonl` report whose `file_digests` match the current snapshot (repeatable; stale or legacy reports without `file_digests` are safely re-evaluated with a stderr warning; bypassed by `--audit`) |
| `--sample-prior-killed <N>` | `0` | Deterministically select up to `<N>` mutations skipped by `--skip-killed-from` and force live re-execution (bypassing prior skip, checkpoint reuse, and `--deterministic` pruning). Passing it on the command line without `--skip-killed-from` is a usage error |
| `--fail-on-gaps`, `--no-fail-on-gaps` | `--fail-on-gaps` | Whether a complete run with unsuppressed gaps exits with code `2`. `--no-fail-on-gaps` (or `fail_on_gaps = false`) exits `0` instead; findings, baselines, and exit codes `1`, `3`, and `130` are unchanged, and the last flag wins |
| `--ignore-likely-equivalent` | `false` | Do not fail with exit code `2` solely for gaps annotated as `likely_equivalent` (gate only; findings remain reported and `weakened-test` is never ignored) |
| `--write-baseline <FILE>` | — | Atomically write current gap entries (with `id`, location, rule, expression, mutation, and preserved `"reason"` fields; excluding inline `# tmt:ignore`) to `<FILE>` when `exit_code != 3`. Preserves existing non-empty baselines when 0 candidates are evaluated and merges out-of-scope entries during partial runs unless `--replace-baseline` is passed |
| `--replace-baseline` | `false` | Replace the entire `--write-baseline` file instead of preserving out-of-scope entries or guarding empty runs |
| `--shard <INDEX/COUNT>` | `0/1` | Partition candidate IDs deterministically (`int(id, 16) % COUNT == INDEX`, `0 <= INDEX < COUNT`) |
| `--checkpoint <FILE>` | — | Lock and resume completed verdicts from an append-only JSONL journal bound to the exact snapshot, interpreter, environment, baseline signature, observations, and edit plan (reusable across `-j/--jobs` changes). The environment fingerprint covers every variable the tests can see, so a change to any of them (including `SSH_AUTH_SOCK` after a new login, or CI variables such as `GITHUB_RUN_ATTEMPT`) invalidates the journal; only a few shell/terminal session variables (`SHLVL`, `OLDPWD`, `TERM_SESSION_ID`, `TMUX`, `SSH_CONNECTION`, …) are ignored, and those are also removed from the test environment. Use `--checkpoint-reset-on-mismatch` to start over automatically, or `env -i` / a fixed environment to resume across sessions. Malformed records are rejected before any mutation runs, and a header cut off by a crash is rewritten. Incomplete verdicts (`error`, `timeout`, or interrupted `not-evaluated` items) are never cached, so re-running with the same `--checkpoint` reuses completed results and re-evaluates only remaining or incomplete mutations. Pytest `--junitxml` (also `--junit-xml`), `--log-file` (including ini `log_file`) and `--basetemp` paths must not overlap checkpoint or report paths after remapping. TMT checks merged arguments and plugin option assignments before collection. A temporary directory cannot be a symlink, the original project or any of its ancestors |
| `--checkpoint-reset-on-mismatch` | `false` | Warn and reset `--checkpoint` instead of exiting with code `1` when its campaign identity no longer matches |
| `-q, --quiet` | `false` | Suppress progress updates and advisory warnings on `stderr` (usage, configuration, pytest baseline, and unmatched `--id` errors are always printed; the `--fail-on-empty` reason is not, but every report format includes it, SARIF in `invocations[].toolExecutionNotifications`) |
| `--no-config` | `false` | Ignore `tmt.toml` and `[tool.tmt]` in `pyproject.toml` |

### Project configuration (`pyproject.toml` or `tmt.toml`)

You can store default `analyze` options under `[tool.tmt]` in `<root>/pyproject.toml`, or under `[python]` in a [`tmt.toml`](#sharing-tmttoml-with-other-languages) (loaded automatically unless `--no-config` is passed; explicit CLI flags always override, and passing `--` on the CLI overrides `pytest_args`). Runner-specific overrides can be placed under `[tool.tmt.spawn]` or `[tool.tmt.forkserver]`, keeping shared settings such as `exclude`, `copy_exclude`, and `pytest_args` in `[tool.tmt]`. When `[tool.tmt].runner = "forkserver"` is read on a non-Linux host without an explicit `--runner forkserver` CLI flag, `tmtpy` warns and falls back to `spawn` (applying `[tool.tmt.spawn]` if present).

Unknown keys and invalid values are errors: `tmtpy analyze` lists every problem on `stderr` and exits with code `1`, even with `--quiet`, when a CLI flag overrides the value, or when the problem is in the table of the runner not in use. Fix the entry, or pass `--no-config` to run without the configuration:

```toml
[tool.tmt]
paths = ["src"]
deterministic = true
format = "text"
exclude_rule = ["return-value"]
pytest_args = ["-o", "addopts="] # e.g. ["--hypothesis-seed=0"] when using Hypothesis

[tool.tmt.spawn]
jobs = 2

[tool.tmt.forkserver]
jobs = 4
```

`rule` and `exclude_rule` take lists of rules. Command-line `--rule` flags replace the configured `rule` list.

#### Sharing `tmt.toml` with other languages

All Targeted Mutation Testing tools can read one `tmt.toml`. Each reads the table named after its language, so `tmtpy` uses `[python]`, with the same keys as `[tool.tmt]`:

```toml
# tmt.toml or .config/tmt.toml
[python]
paths = ["src"]
exclude_rule = ["rounding-order"]

[python.spawn]
jobs = 2

[ts] # read by the TypeScript tool, ignored here
```

- **Search:** `tmt.toml` and `.config/tmt.toml` in `--root`, then in each parent directory up to the one that contains `.git`. The nearest file wins, and nothing is merged. Outside a repository only `--root` is searched. `tmtpy` prints which `tmt.toml` it uses, unless `--quiet` is passed on the command line; `quiet = true` in a file does not hide it.
- **Sections:** `[rust]`, `[c]`, `[go]`, `[kotlin]`, `[swift]`, `[python]`, `[ts]` and `[fstar]` are known. Other languages' tables are ignored without being checked. An unknown section, or a key outside a section, is an error.
- **Conflicts:** configure `tmtpy` in one place. Settings in both `[python]` and `[tool.tmt]` are an error, as is having both `tmt.toml` and `.config/tmt.toml` in one directory. An empty table does not count, and a `tmt.toml` without `[python]` leaves `[tool.tmt]` in effect.
- **Paths:** in a `tmt.toml`, `baseline`, `baseline_log` and `skip_killed_from` are relative to the directory that contains it (for `.config/tmt.toml`, the directory above `.config`). Source and test selections such as `paths`, `test`, `lines` and `exclude` are relative to `--root` as usual.
- **Safety:** the file must be a regular UTF-8 file of at most 1 MiB without control or bidirectional formatting characters; neither it nor `.config` may be a symbolic link. A file found above `--root` must belong to you or to root and must not be writable by its group or by others, because its settings can run commands; otherwise `tmtpy` stops, and `--no-config` ignores the file.

---

## How it works, soundness & limits

```mermaid
flowchart LR
    A["Resolve Scope & AST Sites<br/>(move-resilient IDs)"] --> B["Pytest Baseline Gate<br/>(ordinary + probe when applicable)"]
    B --> C["Summarize Exact Scalars<br/>(int deltas, float extrema, 3-bit classes)"]
    C --> D["Plan Edits<br/>(operators, thresholds, margins, AST rules)"]
    D -->|"--deterministic & same"| E["INPUT GAP [observed]<br/>(0 replays)"]
    D -->|"targeted edit not evaluated"| I["UNREACHED [observed]<br/>(0 replays)"]
    D -->|"targeted non-comparison edit / --deterministic probe edit"| F["Import Overlay Replay<br/>(+ audit-hook fallback)"]
    D -->|"default comparison / --full AST / --source-only"| G["Physical Source Replay<br/>(opcode/line activation trace)"]
    F --> H["KILLED / GAP / Witness Check"]
    G --> H
```

### Execution & soundness guarantees

1. **Baseline parity gate.** Before running any mutation, `tmtpy` runs an ordinary `pytest` baseline in a clean snapshot. Whenever something is observed (any candidate in `targeted`, or comparison sites in `conventional` and `full`), it runs a second instrumented `pytest` baseline and verifies identical collected node lists, execution order, and per-phase outcomes.
2. **In-frame operand observation.** Standalone comparisons stay in their original Python stack frame so operand evaluation order, short-circuiting, and `sys._getframe` callers remain intact. Constant-RHS scalar comparisons use a single callback (`constant_rhs`); dynamic comparisons pair frame-keyed `left` and `right` callbacks. Only exact `int` (excluding `bool`), finite `float`, and bounded `str`/`bytes` (`<= 4096` units) are summarized; custom types, subclasses, mixed scalar types, `NaN`, `±inf`, or interrupted evaluations mark the site `unknown` and disable proof-based pruning.
3. **Interval & 3-bit mask algebra.** Observed `int` differences (`left - right`) directly yield the closed interval of equivalent thresholds or variable-RHS margins in a constant number of arithmetic operations regardless of interval width, supporting arbitrary-precision Python integers. Unshifted operator replacements are decided by a 3-bit `(less, equal, greater)` mask proven equivalent to pairwise evaluation in [Observation.lean](verification/lean/Observation.lean).
4. **Causally gated `killed` verdicts.** Physical source replays track bytecode instruction offsets (`f_trace_opcodes`) for expressions and line events for diff reverts; import overlays wrap replaced expressions with an activation tap. A failing trial is classified as `killed` only if pytest exited with test failures following the baseline prefix after activating the mutated site, or if pytest collection itself failed after the mutation was activated (excluding non-viable `__slots__` mutations)—preventing unrelated broken imports or flaky tests from masquerading as killed mutants.
5. **Reach-filtered overlays for the default profile.** The same instrumented baseline records which logic, arithmetic, slice, condition, exception and similar sites your tests evaluated. A site that was never evaluated is reported as `unreached` without a trial. For the others, one import hook compiles the changed syntax tree in memory in the trial process, together with the activation tap, so no file is rewritten and nothing is rebuilt. The filter is not used when it could be wrong: when tests start child processes that may run project code, when a project file is loaded without instrumentation, or with `--verify-survivors`. Overlay trials, including those that time out, fall back to a physical source edit when child processes or a loader bypass are detected, or when a test opens the edited file. `inspect.getsource` and the import hook's `get_source` return the edited text, as they would after a physical edit. `--audit` checks both decisions against physical edits.
6. **Isolated snapshots & process-group cleanup.** The snapshot excludes `.git`, `.venv`, caches (`.pytest_cache`, `.hypothesis`—pass `--copy-include .hypothesis` to include a saved Hypothesis example database, `.ruff_cache`, `.mypy_cache`), package-root `dist`/`build` (pass `--copy-include build/<path>` for built CLIs or data the tests read), `node_modules`, and external symlinks (rewriting internal absolute symlinks into snapshot-relative links). Per-trial copies try native `copyfile(3)` (`COPYFILE_CLONE`) on macOS and `cp -a --reflink=auto` on Linux before falling back to `cp` / `shutil.copytree`, and workers run in dedicated sessions (`start_new_session=True`) waited via `kqueue`/`pidfd` (with `subprocess.wait` fallback) and cleaned up with `SIGKILL` to the process group.
7. **Guarded Linux forkserver (`--runner forkserver`).** On Linux, an opt-in broker preloads `pytest` once per worker lane and forks isolated trial processes while keeping fresh subprocesses for baselines and `--audit`. During startup and warm-baseline validation, custom startup hooks (`sitecustomize`, `usercustomize`, or executable `.pth` imports other than standard setuptools `distutils-precedence.pth`), module shadowing, or baseline mismatches fall back to `spawn` with a diagnostic on `stderr`; broker failures after dispatching a trial surface as incomplete evidence rather than risking duplicate execution. Workers bind their lifetime to the broker via `PR_SET_PDEATHSIG` and inherit the broker's `PYTHONHASHSEED` across trials within a lane (unlike `spawn`, which uses a fresh seed per trial; see [docs/design/forkserver.md](docs/design/forkserver.md)).

### Assumptions & known limits

- **Determinism contract:** `--deterministic` assumes repeatable test collection, execution order, operand values, and side effects. The reach filter of the default profile only assumes that tests evaluate the same code on every run; pass `--verify-survivors` or `--audit` if they do not. Nondeterministic suites should stick to the default mode or pair `--deterministic` with `--verify-survivors` / `--audit`.
- **Serial pytest inside workers:** Run pytest in its standard serial mode inside each trial (do not pass `pytest-xdist` `-n` flags); scale horizontally with `tmtpy analyze -j <N>` or `tmtpy analyze --shard <INDEX/COUNT>`.
- **Tracing & loader boundaries:** Child subprocesses, C extensions, custom import loaders, or pytest plugins that replace `sys.settrace` (such as coverage tracers) can prevent activation or observation tracking; detected subprocess spawns and observed-file loader bypasses emit an advisory warning before evaluation starts (also recorded as `observation_warning` in JSON/JSONL) and restrict or disable observation-based classification and pruning (preserving them only for unrelated candidates when all spawned children are provably harmless to project code; `multiprocessing` workers and subinterpreters count as children), while lost trace hooks surface as incomplete evidence (exit `3`). One unusual setup is not recognized: a test that passes the text of a source file to `exec()` leaves its code `unreached`. For tests that exercise Python CLIs via `subprocess`, pass `--trace-subprocesses` to observe mutation activation inside Python child processes.
- **Changed control flow can hang:** negating a condition or changing an update may make a test wait or loop forever. The default profile avoids the usual cases in `while` loops, but not recursion or waiting code. Such a trial ends with `TIMEOUT` and exit code `3`; pass `--timeout-as-killed` to count it as caught.
- **Witness synthesis scope:** Concrete `[verified]` assertions cover both direct comparison-returning functions (for `INPUT GAP` and `ASSERTION GAP`) and in-place assertion strengthening for bare calls in existing tests (including class methods, multi-line functions, and `SOURCE SURVIVOR` gaps). Reported distinguishing operands are algebraic comparison witnesses that may still be constrained by higher-level callers.
- **External side effects:** Relative file writes stay inside each disposable trial copy, whereas tests writing to hardcoded absolute paths or external network services carry the same side effects as running `pytest` directly.

### Benchmarks

On a small order service with 20 seeded bugs that its tests miss, the default profile led to 17 of them, against 6 for the comparison-only default of 0.12.2 and 20 for `--full`. It used 28 s of CPU time, against 8 s and 79 s. The fixture was written for this project, so treat the numbers as an illustration rather than a forecast; see [the profile comparison](benchmarks/README.md#profiles-cost-and-seeded-bugs).

[benchmarks/README.md](benchmarks/README.md) documents reproducible serial comparisons against **Mutmut 3.8.1**, **pytest-gremlins 1.15.0**, and **Cosmic Ray 8.9.0** on CPython 3.12 / pytest 9.2 (confirming verdict parity on matched conventional edits while inferring additional threshold survivors without replay), alongside paired measurements for native CoW/wait/probe optimizations (23–28% campaign wall-time reduction; [docs/design/performance.md](docs/design/performance.md)) and the Linux forkserver (26–27% reduction in an isolated Linux guest).

---

## Development & formal verification

```sh
python -m pip install -e . ruff
python -m pytest
ruff check .

# Combinatorial PICT seed checks (every model under verification/pict/)
for seed in verification/pict/*.seed.tsv; do
  python3 scripts/pict-check "${seed%.seed.tsv}.tsv" "$seed"
done

# TLA+ / TLC protocols, bounded dispatch and full-suite verdicts
for model in Campaign WorkerWait ForkServer Dispatch Subset; do
  tla2tools -workers 1 -config "verification/tla/${model}.cfg" "verification/tla/${model}.tla"
done

# Each negative configuration must fail on the specified invariant (TLC exit 12).
for pair in Dispatch-unbounded:Bounded Dispatch-unguarded:NoLateStart Dispatch-shared:NoTempConflict \
            Dispatch-hook:NoStartDuringHook Dispatch-peer:NoContaminatedResult \
            Subset-duplicate:OneReplay Subset-timeout:NoFalseKill Subset-failure:NoFalseKill Subset-dirty:CleanStart \
            Subset-cache:SoundResume; do
  status=0
  log=$(tla2tools -workers 1 -config "verification/tla/${pair%:*}.cfg" "verification/tla/${pair%%-*}.tla" 2>&1) || status=$?
  test "$status" -eq 12 && echo "$log" | grep -F "Invariant ${pair#*:} is violated" || exit 1
done
```

Design notes:
- [Core architecture & execution model](docs/design/targeted-mutation-python.md)
- [Replay & observation performance](docs/design/performance.md)
- [Linux pytest forkserver protocol](docs/design/forkserver.md)
- [Lean 4 order-class & boundary proofs](verification/lean/Observation.lean)

## Related implementations & prior work

`targeted-mutation-python` is the Python sibling of:
- **Rust (`cargo tmt`):** [github.com/t-k/targeted-mutation](https://github.com/t-k/targeted-mutation)
- **JavaScript / TypeScript (`targeted-mutation`):** [github.com/t-k/targeted-mutation-ts](https://github.com/t-k/targeted-mutation-ts)
- **Go (`targeted-mutation-go`):** [github.com/t-k/targeted-mutation-go](https://github.com/t-k/targeted-mutation-go)
- **Kotlin:** [github.com/t-k/targeted-mutation-kotlin](https://github.com/t-k/targeted-mutation-kotlin)
- **F\* and Pulse:** [github.com/t-k/targeted-mutation-fstar](https://github.com/t-k/targeted-mutation-fstar)
- **Swift:** [github.com/t-k/targeted-mutation-swift](https://github.com/t-k/targeted-mutation-swift)

Generating mutants from runtime test observations is known in the literature as *test-aware mutant generation*, alongside related lines of work such as SEMu (symbolic execution to kill surviving mutants), DSpot (assertion amplification), the W-method (distinguishing sequences for finite state machines), and Meta's ACH. Like its Rust, TypeScript, and Go siblings, `targeted-mutation-python` occupies the **SMT-solver-free, AI-free** corner of that design space: record compact runtime extrema and solve undistinguished intervals directly.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
