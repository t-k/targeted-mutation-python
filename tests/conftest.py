"""Pytest configuration for Longest Processing Time first (LPT) xdist scheduling."""

from __future__ import annotations

_TIER0_NODEIDS: frozenset[str] = frozenset(
    {
        "test_full_targeted.py::test_review_r2_regressions",
        "test_full_targeted.py::test_e2e_pure_condition_constant_and_side_effect_counterexamples",
        "test_full_targeted.py::test_review_regressions_soundness_and_audit",
    }
)

_TIER1_NODEIDS: frozenset[str] = frozenset(
    {
        "test_full_targeted.py::test_e2e_compare_literals_int_float_str_and_signed",
        "test_full_targeted.py::test_e2e_arith_and_unary_in_compare",
        "test_dogfood_v021.py::test_codex_r2_regressions",
        "test_full_targeted.py::test_e2e_boolop_short_circuit_and_value_context",
        "test_full_targeted.py::test_e2e_chained_compare_eval_once_and_short_circuit",
    }
)

_TIER2_MODULES: frozenset[str] = frozenset(
    {
        "test_dogfood_ux.py",
        "test_dogfood_v021.py",
        "test_dogfood_v020.py",
        "test_v011_fixes.py",
        "test_adoption_features.py",
        "test_dogfood_v051.py",
        "test_dogfood_v052.py",
        "test_dogfood_v080.py",
        "test_dogfood_v030.py",
        "test_dogfood_v081.py",
        "test_dogfood_v070.py",
    }
)


def _normalize_nodeid(nodeid: str) -> str:
    return nodeid.removeprefix("tests/")


def lpt_priority_rank(nodeid: str) -> int:
    """Return a priority rank in 0..3 (lower runs earlier under xdist load)."""
    normalized = _normalize_nodeid(nodeid)
    base_nodeid = normalized.partition("[")[0]
    if base_nodeid in _TIER0_NODEIDS:
        return 0
    if base_nodeid in _TIER1_NODEIDS:
        return 1
    module_name = base_nodeid.partition("::")[0]
    if module_name in _TIER2_MODULES:
        return 2
    return 3


def is_xdist_active(config: object | None) -> bool:
    """Return True on both the xdist controller and xdist worker processes."""
    if config is None:
        return True
    if hasattr(config, "workerinput"):
        return True
    option = getattr(config, "option", None)
    dist = getattr(option, "dist", "no") if option is not None else "no"
    return bool(dist and dist != "no")


def order_items_for_xdist(items: list) -> None:
    """Sort heaviest E2E items first and pair each heavy item with one light item.

    xdist LoadScheduling (--maxschedchunk=1) initially dispatches 2 consecutive
    items (MIN_PENDING = 2) to each worker. Interleaving one fast rank-3 item
    after each rank-0/rank-1 item prevents any worker from receiving two 30s+
    campaigns in its initial pair.
    """
    heavy: list = []
    medium: list = []
    light: list = []
    for item in items:
        rank = lpt_priority_rank(item.nodeid)
        if rank <= 1:
            heavy.append((rank, item))
        elif rank == 2:
            medium.append(item)
        else:
            light.append(item)
    heavy.sort(key=lambda pair: pair[0])

    ordered: list = []
    light_idx = 0
    for _, h_item in heavy:
        ordered.append(h_item)
        if light_idx < len(light):
            ordered.append(light[light_idx])
            light_idx += 1
    ordered.extend(medium)
    ordered.extend(light[light_idx:])
    items[:] = ordered


def pytest_collection_modifyitems(config: object, items: list) -> None:
    """Apply deterministic LPT scheduling only when running under pytest-xdist."""
    if is_xdist_active(config):
        order_items_for_xdist(items)
