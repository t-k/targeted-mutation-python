"""Compare what the profiles cost and which seeded bugs they lead to.

The fixture is a small order service whose tests pass and cover most lines, but miss the
bugs in ``FAULTS``. A profile finds a bug when it reports a gap on the line of the bug.
CPU time includes all child processes, so it depends less on other load than wall time.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from replay_performance import reference_tree

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
    "src/orders/__init__.py": "",
    "src/orders/pricing.py": '''"""Prices in cents."""

FREE_SHIPPING = 5000


def subtotal(lines):
    total = 0
    for line in lines:
        if line.get("cancelled", False):
            continue
        total += line["price"] * line["quantity"]
    return total


def discount(cents, percent):
    return cents * percent // 100


def shipping(cents, express, member):
    if cents >= FREE_SHIPPING and not express:
        return 0
    if member or cents >= 3000:
        return 300
    return 900 if express else 500


def installments(cents, count):
    base = cents // count
    return [base + 1] * (cents % count) + [base] * (count - cents % count)


def capped(cents, limit=None):
    if limit is not None:
        return min(cents, limit)
    return cents
''',
    "src/orders/stock.py": '''"""Stock levels and reservations."""


class OutOfStock(Exception):
    pass


def reserve(stock, sku, quantity):
    if quantity <= 0:
        raise ValueError("quantity must be positive")
    if sku not in stock:
        raise KeyError(sku)
    if stock[sku] < quantity:
        raise OutOfStock(sku)
    stock[sku] -= quantity
    return stock[sku]


def level(stock, sku, default=0):
    try:
        return int(stock[sku])
    except (KeyError, ValueError):
        return default


def newest(events, limit):
    ordered = sorted(events, key=lambda event: event["at"], reverse=True)
    return ordered[:limit]


def page(items, number, size):
    start = (number - 1) * size
    return items[start : start + size]


def restock(stock, incoming):
    for sku, quantity in incoming.items():
        stock[sku] = stock.get(sku, 0) + quantity
    return stock
''',
    "src/orders/access.py": '''"""Who may see and change an order."""

import time


def can_edit(user, order):
    if user is None or user.get("blocked"):
        return False
    return user["id"] == order["owner"] or user.get("admin", False)


def expired(session, now=None):
    now = time.time() if now is None else now
    return now - session["created"] > session.get("ttl", 3600)


def visible(orders, user):
    return [order for order in orders if order["public"] or can_edit(user, order)]


def label(order):
    status = "paid" if order.get("paid") else "open"
    return "#" + str(order["id"]) + " (" + status + ")"
''',
    "tests/test_orders.py": '''import pytest

from orders import access, pricing, stock


def test_subtotal():
    lines = [{"price": 100, "quantity": 1}, {"price": 250, "quantity": 1}]
    assert pricing.subtotal(lines) == 350


def test_discount():
    assert pricing.discount(200, 15) == 30


def test_shipping():
    assert pricing.shipping(6000, False, False) == 0
    assert pricing.shipping(1000, False, False) == 500
    assert pricing.shipping(1000, True, False) == 900
    assert pricing.shipping(3500, True, True) == 300


def test_installments():
    assert pricing.installments(900, 3) == [300, 300, 300]


def test_capped():
    assert pricing.capped(800) == 800
    assert pricing.capped(500, 500) == 500


def test_reserve():
    levels = {"a": 5}
    assert stock.reserve(levels, "a", 2) == 3
    with pytest.raises(stock.OutOfStock):
        stock.reserve(levels, "a", 9)
    with pytest.raises(Exception):
        stock.reserve(levels, "a", 0)
    with pytest.raises(KeyError):
        stock.reserve(levels, "b", 1)


def test_level():
    assert stock.level({"a": "4"}, "a") == 4
    assert stock.level({}, "a") == 0


def test_newest():
    assert stock.newest([{"at": 1}], 5) == [{"at": 1}]


def test_page():
    assert stock.page([1, 2, 3], 1, 3) == [1, 2, 3]


def test_restock():
    assert stock.restock({"a": 1}, {"a": 2}) == {"a": 3}


def test_can_edit():
    order = {"owner": 1}
    assert access.can_edit({"id": 1}, order)
    assert not access.can_edit({"id": 2}, order)
    assert not access.can_edit(None, order)


def test_expired():
    assert not access.expired({"created": 100, "ttl": 50}, now=120)
    assert access.expired({"created": 100, "ttl": 50}, now=200)


def test_visible():
    assert len(access.visible([{"public": True}], None)) == 1


def test_label():
    assert access.label({"id": 7, "paid": True}) == "#7 (paid)"
''',
}
# (category, file, original text, buggy text): bugs that the tests above do not notice.
FAULTS = (
    ("comparison", "pricing.py", "cents >= FREE_SHIPPING", "cents > FREE_SHIPPING"),
    ("comparison", "stock.py", "stock[sku] < quantity", "stock[sku] <= quantity"),
    ("comparison", "access.py", '> session.get("ttl"', '>= session.get("ttl"'),
    ("logic", "pricing.py", "and not express", ""),
    ("logic", "pricing.py", "if member or cents >= 3000", "if cents >= 3000"),
    ("logic", "access.py", ' or user.get("blocked")', ""),
    ("arithmetic", "pricing.py", 'line["price"] * line["quantity"]', 'line["price"]'),
    ("arithmetic", "pricing.py", "cents * percent // 100", "cents // 100 * percent"),
    ("arithmetic", "pricing.py", "[base + 1]", "[base]"),
    ("arithmetic", "stock.py", "(number - 1) * size", "(number - 1)"),
    ("min/max", "pricing.py", "min(cents, limit)", "max(cents, limit)"),
    ("order", "stock.py", ", reverse=True", ""),
    ("slice", "stock.py", "ordered[:limit]", "ordered"),
    ("slice", "stock.py", "start : start + size", "start :"),
    ("condition", "pricing.py", 'if line.get("cancelled", False):', "if False:"),
    ("none/default", "stock.py", "stock.get(sku, 0)", "stock[sku]"),
    ("exception", "stock.py", "(KeyError, ValueError)", "KeyError"),
    ("exception", "stock.py", 'raise ValueError("quantity must be positive")', "raise KeyError()"),
    ("literal", "access.py", "3600", "60"),
    ("literal", "access.py", '"open"', '""'),
)


def python(root, arguments, source=None):
    paths = [str(source)] if source else []
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(paths),
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=1800,
    )


def write_fixture(root):
    for name, text in FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def fault_lines(root):
    """Check that the tests miss every fault, and return the line that each one changes."""
    lines = []
    for category, name, old, new in FAULTS:
        path = root / "src" / "orders" / name
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            raise RuntimeError(f"{name} must contain {old!r} once")
        path.write_text(text.replace(old, new), encoding="utf-8")
        try:
            result = python(root, ["-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"])
        finally:
            path.write_text(text, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"the tests notice {old!r} -> {new!r}\n{result.stdout}")
        lines.append((category, f"src/orders/{name}", text[: text.index(old)].count("\n") + 1))
    return lines


def campaign(root, source, arguments, jobs):
    before = os.times()
    start = perf_counter()
    result = python(
        root,
        ["-m", "targeted_mutation_python", "analyze", *arguments, "-j", str(jobs)]
        + ["--timeout", "120", "--no-config", "--quiet", "--format", "json"],
        source,
    )
    wall = perf_counter() - start
    after = os.times()
    if result.returncode not in {0, 2}:
        raise RuntimeError(f"exit {result.returncode}: {result.stderr}")
    cpu = after.children_user + after.children_system
    cpu -= before.children_user + before.children_system
    return wall, cpu, json.loads(result.stdout)


def summarize(samples, faults):
    report = samples[0][2]
    verdicts = [{item["id"]: item["status"] for item in sample[2]["results"]} for sample in samples]
    gaps = [
        item
        for item in report["results"]
        if item["status"] in {"input-gap", "assertion-gap", "source-survivor"}
    ]
    found = [
        any(item["path"] == path and item["line"] <= line <= item["end_line"] for item in gaps)
        for _, path, line in faults
    ]
    missed = [FAULTS[index][2] for index, hit in enumerate(found) if not hit]
    counts = report["counts"]
    return {
        "wall_seconds": [round(sample[0], 3) for sample in samples],
        "cpu_seconds": [round(sample[1], 3) for sample in samples],
        "median_wall_seconds": round(statistics.median(sample[0] for sample in samples), 3),
        "median_cpu_seconds": round(statistics.median(sample[1] for sample in samples), 3),
        "verdicts_repeat": all(item == verdicts[0] for item in verdicts),
        "counts": {
            key: counts[key]
            for key in (
                "candidates", "killed", "survived", "unreached", "mutants_run",
                "mutation_replays", "source_runs", "avoided",
            )
        },
        "faults_found": sum(found),
        "faults_missed": missed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", help="Git revision whose default profile is compared")
    parser.add_argument("--rounds", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tmt-broad-targeted-") as directory:
        root = Path(directory).resolve()
        project = root / "project"
        write_fixture(project)
        faults = fault_lines(project)
        working = ROOT / "src"
        modes = {
            "targeted": (working, []),
            "targeted --deterministic": (working, ["--deterministic"]),
            "full": (working, ["--full"]),
            "full --deterministic": (working, ["--full", "--deterministic"]),
        }
        commit = None
        if options.reference:
            commit, reference = reference_tree(options.reference, root / "reference")
            modes = {
                "reference targeted": (reference, []),
                "reference targeted --deterministic": (reference, ["--deterministic"]),
            } | modes
        samples = {name: [] for name in modes}
        names = list(modes)
        for step in range(options.rounds):
            shift = step % len(names)
            for name in names[shift:] + names[:shift]:
                source, arguments = modes[name]
                samples[name].append(campaign(project, source, arguments, options.jobs))
        results = {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "reference": commit,
            "rounds": options.rounds,
            "jobs": options.jobs,
            "faults": len(FAULTS),
            "modes": {name: summarize(values, faults) for name, values in samples.items()},
        }
    output = json.dumps(results, indent=2) + "\n"
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
