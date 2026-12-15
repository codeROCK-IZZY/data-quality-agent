import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from langgraph.types import Command

from dq.agent import check_graph, explain_alerts, onboarding_graph
from dq.data import CORRUPTIONS, batch
from dq.rules import Rule, propose, propose_naive, validate

DAY = pd.Timestamp("2026-01-01")


@pytest.fixture(scope="module")
def baseline() -> list[pd.DataFrame]:
    return [batch(d, 1) for d in range(14)]


@pytest.fixture(scope="module")
def rules(baseline: list[pd.DataFrame]) -> list[Rule]:
    return propose(baseline)


def day(d: int) -> pd.Timestamp:
    return DAY + pd.Timedelta(days=d)


def test_batches_are_reproducible() -> None:
    pd.testing.assert_frame_equal(batch(3, 1), batch(3, 1))


def test_proposed_rules_cover_structure_and_drift(rules: list[Rule]) -> None:
    kinds = {r.kind for r in rules}
    assert {
        "schema",
        "row_count",
        "unique",
        "range",
        "drift_numeric",
        "allowed_values",
        "pattern",
        "freshness",
        "depends_on",
    } <= kinds
    dep = next(r for r in rules if r.kind == "depends_on")
    assert (dep.column, dep.params["source"]) == ("currency", "country")
    assert next(r for r in rules if r.id == "range:amount").params["min"] >= 0


def test_clean_days_pass(rules: list[Rule]) -> None:
    for d in (20, 21, 40):
        assert validate(batch(d, 1), rules, day(d)) == []


@pytest.mark.parametrize("corruption", CORRUPTIONS, ids=lambda c: c.name)
def test_each_corruption_is_caught_and_localised(rules: list[Rule], corruption) -> None:  # type: ignore[no-untyped-def]
    alerts = validate(corruption.apply(batch(150, 1), np.random.default_rng(3)), rules, day(150))
    assert alerts, corruption.name
    assert any(a.column == corruption.column for a in alerts)


def test_naive_rules_flag_clean_days_or_miss_drift(baseline: list[pd.DataFrame]) -> None:
    naive = propose_naive(baseline)
    price_bug = CORRUPTIONS[7].apply(batch(150, 1), np.random.default_rng(0))
    assert validate(price_bug, naive, day(150)) == [] or any(validate(batch(d, 1), naive, day(d)) for d in range(14, 40))


def test_rules_are_plain_json(rules: list[Rule]) -> None:
    json.dumps([r.to_dict() for r in rules])


def test_explanation_names_column_and_cause(rules: list[Rule]) -> None:
    bad = CORRUPTIONS[9].apply(batch(150, 1), np.random.default_rng(0))
    text = explain_alerts(validate(bad, rules, day(150)), "orders")
    assert "order_ts" in text and "re-delivered" in text


def test_onboarding_waits_for_approval_and_reviewer_can_edit(tmp_path, baseline) -> None:  # type: ignore[no-untyped-def]
    paths = []
    for i, b in enumerate(baseline[:7]):
        p = tmp_path / f"b{i}.csv"
        b.to_csv(p, index=False)
        paths.append(str(p))
    g = onboarding_graph(tmp_path / "rules")
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    paused = g.invoke({"table": "orders", "baseline_paths": paths}, cfg)
    proposed = paused["__interrupt__"][0].value["proposed_rules"]
    assert not (tmp_path / "rules").exists()  # nothing saved before approval
    kept = [r for r in proposed if not r["kind"].startswith("drift")]
    done = g.invoke(Command(resume=kept), cfg)
    saved = json.loads(Path(done["saved_to"]).read_text(encoding="utf-8"))
    assert len(saved) == len(kept)

    bad = tmp_path / "bad.csv"
    CORRUPTIONS[4].apply(batch(150, 1), np.random.default_rng(0)).to_csv(bad, index=False)
    out = check_graph().invoke(
        {"table": "orders", "batch_path": str(bad), "batch_day": str(day(150).date()), "rules_path": done["saved_to"]}
    )
    assert out["decision"] == "quarantine" and "order_id" in out["explanation"]


def test_rejecting_saves_nothing(tmp_path, baseline) -> None:  # type: ignore[no-untyped-def]
    paths = []
    for i in range(3):
        p = tmp_path / f"b{i}.csv"
        baseline[i].to_csv(p, index=False)
        paths.append(str(p))
    g = onboarding_graph(tmp_path / "rules")
    cfg = {"configurable": {"thread_id": "r"}}
    g.invoke({"table": "orders", "baseline_paths": paths}, cfg)
    out = g.invoke(Command(resume=False), cfg)
    assert "saved_to" not in out


def test_too_little_baseline_is_refused(baseline: list[pd.DataFrame]) -> None:
    with pytest.raises(ValueError, match="at least 3"):
        propose(baseline[:2])
