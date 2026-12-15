"""Evaluation: catch corrupted batches without crying wolf on clean ones.

Rules are learned from 14 clean days. Then 60 later clean days (different weekdays, seasonal drift,
random variation) measure false alarms, and every corruption is injected into 10 later days each to
measure detection and whether the alert points at the damaged column.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from .data import CORRUPTIONS, batch
from .rules import Rule, propose, propose_naive, validate

SEED = 1
BASELINE_DAYS = range(0, 14)
CLEAN_DAYS = range(14, 74)
PER_CORRUPTION = 10


def day_ts(day: int) -> pd.Timestamp:
    return pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)


def proposers() -> dict[str, Callable[[list[pd.DataFrame]], list[Rule]]]:
    def without(kinds: set[str]) -> Callable[[list[pd.DataFrame]], list[Rule]]:
        return lambda b: [r for r in propose(b) if r.kind not in kinds]

    return {
        "learned tolerances + drift + structure (this project)": propose,
        "without drift (PSI) checks": without({"drift_numeric", "drift_categorical"}),
        "without row-count, freshness and cross-column checks": without({"row_count", "freshness", "depends_on"}),
        "hand-written style: observed min/max and categories": propose_naive,
    }


def evaluate() -> dict[str, Any]:
    baseline = [batch(d, SEED) for d in BASELINE_DAYS]
    clean = [(d, batch(d, SEED)) for d in CLEAN_DAYS]
    rng = np.random.default_rng(42)
    corrupted = []
    for i, c in enumerate(CORRUPTIONS):
        for k in range(PER_CORRUPTION):
            d = 100 + i * PER_CORRUPTION + k
            corrupted.append((c, d, c.apply(batch(d, SEED), rng)))

    out: dict[str, Any] = {
        "baseline_days": len(baseline),
        "clean_batches": len(clean),
        "corrupted_batches": len(corrupted),
        "proposers": {},
    }
    for name, prop in proposers().items():
        rules = prop(baseline)
        false_alarm_batches = 0
        noisy_rules: dict[str, int] = {}
        for d, df in clean:
            alerts = validate(df, rules, day_ts(d))
            false_alarm_batches += bool(alerts)
            for a in alerts:
                noisy_rules[a.rule] = noisy_rules.get(a.rule, 0) + 1
        per: dict[str, dict[str, int]] = {}
        for c, d, df in corrupted:
            alerts = validate(df, rules, day_ts(d))
            r = per.setdefault(c.name, {"batches": 0, "detected": 0, "localised": 0})
            r["batches"] += 1
            r["detected"] += bool(alerts)
            r["localised"] += any(a.column == c.column for a in alerts)
        detected = sum(v["detected"] for v in per.values())
        out["proposers"][name] = {
            "rules": len(rules),
            "false_alarm_rate": round(false_alarm_batches / len(clean), 4),
            "noisiest_rules": sorted(noisy_rules.items(), key=lambda kv: -kv[1])[:4],
            "detection_rate": round(detected / len(corrupted), 4),
            "localisation_rate": round(sum(v["localised"] for v in per.values()) / len(corrupted), 4),
            "per_corruption": per,
        }
    out["sensitivity"] = sensitivity(baseline)
    return out


def sensitivity(baseline: list[pd.DataFrame]) -> dict[str, dict[str, float]]:
    """Where detection stops: the same corruption at decreasing strength (learned rules)."""
    rules = propose(baseline)
    rng = np.random.default_rng(7)

    def price(f: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
        return lambda df: df.assign(amount=(df["amount"] * f).round(2))

    def cents(p: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
        def g(df: pd.DataFrame) -> pd.DataFrame:
            df = df.copy()
            m = rng.random(len(df)) < p
            df.loc[m, "amount"] = df.loc[m, "amount"] * 100
            return df

        return g

    def nulls(p: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
        def g(df: pd.DataFrame) -> pd.DataFrame:
            df = df.copy()
            df.loc[rng.random(len(df)) < p, "email"] = None
            return df

        return g

    def app_loss(p: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
        def g(df: pd.DataFrame) -> pd.DataFrame:
            m = (df["channel"] == "app").to_numpy() & (rng.random(len(df)) < p)
            return df.loc[~m].reset_index(drop=True)

        return g

    sweeps: dict[str, dict[str, Callable[[pd.DataFrame], pd.DataFrame]]] = {
        "prices too high by": {f"{round((f - 1) * 100)}%": price(f) for f in (1.02, 1.05, 1.1, 1.2)},
        "amounts in cents for": {f"{p:.1%} of rows": cents(p) for p in (0.001, 0.002, 0.005, 0.01)},
        "extra missing emails": {f"{p:.1%}": nulls(p) for p in (0.005, 0.01, 0.02, 0.05)},
        "app orders lost": {f"{p:.0%}": app_loss(p) for p in (0.05, 0.1, 0.2, 0.4)},
    }
    out: dict[str, dict[str, float]] = {}
    for name, levels in sweeps.items():
        out[name] = {}
        for label, f in levels.items():
            hits = sum(bool(validate(f(batch(d, SEED)), rules, day_ts(d))) for d in range(300, 310))
            out[name][label] = hits / 10
    return out
