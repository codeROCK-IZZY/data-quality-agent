"""Data-quality rules, the profiler that proposes them, and batch validation.

A rule is plain data (kind, column, parameters), so it can be shown to a person, approved, stored as JSON
and versioned. Two proposers are provided:

- ``propose``: tolerances learned from how much the *clean* baseline batches vary (leave-one-out), plus
  distribution drift (PSI), freshness, row count, uniqueness, patterns and cross-column dependencies.
- ``propose_naive``: what is usually written by hand: observed min and max, observed categories, not
  null if never null. The evaluation compares the two.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")


@dataclass
class Rule:
    kind: str
    column: str
    params: dict[str, Any] = field(default_factory=dict)
    why: str = ""

    @property
    def id(self) -> str:
        return f"{self.kind}:{self.column}"

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON types only (NumPy numbers become Python numbers), so rules can be stored and checkpointed."""
        out: dict[str, Any] = json.loads(json.dumps(asdict(self), default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        return out


@dataclass
class Alert:
    rule: str
    column: str
    observed: str
    expected: str


def _kind(s: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_integer_dtype(s):
        return "int"
    if pd.api.types.is_float_dtype(s):
        return "float"
    return "string"


def _psi(base: np.ndarray, cur: np.ndarray) -> float:
    eps = 1e-4
    base, cur = base + eps, cur + eps
    base, cur = base / base.sum(), cur / cur.sum()
    return float(np.sum((cur - base) * np.log(cur / base)))


def _num_hist(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts: np.ndarray = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)[0].astype(float)
    return counts


def _cat_hist(values: pd.Series, cats: list[str]) -> np.ndarray:
    counts = values.astype(str).value_counts()
    return np.array([counts.get(c, 0) for c in cats] + [counts[~counts.index.isin(cats)].sum()], dtype=float)


def propose(baseline: list[pd.DataFrame]) -> list[Rule]:
    if len(baseline) < 3:
        raise ValueError("need at least 3 clean batches: tolerances are learned from how much they differ")
    pooled = pd.concat(baseline, ignore_index=True)
    rules: list[Rule] = [
        Rule("schema", "*", {"columns": {c: _kind(pooled[c]) for c in pooled.columns}}, "column names and types"),
    ]
    sizes = np.array([len(b) for b in baseline])
    spread = max(4 * sizes.std(), 0.25 * sizes.mean())
    rules.append(
        Rule(
            "row_count",
            "__rows__",
            {"min": int(sizes.mean() - spread), "max": int(sizes.mean() + spread)},
            "daily volume within 4 standard deviations (at least 25%) of the baseline mean",
        )
    )
    for col in pooled.columns:
        s = pooled[col]
        kind = _kind(s)
        rates = [b[col].isna().mean() for b in baseline]
        rules.append(
            Rule(
                "max_null_rate",
                col,
                {"max": round(max(3 * max(rates), max(rates) + 0.005), 4)},
                f"null share up to {max(rates):.2%} in the baseline",
            )
        )
        if all(b[col].is_unique for b in baseline) and kind == "int" and col.endswith("_id") and s.nunique() == len(s):
            rules.append(Rule("unique", col, {}, "never repeated in the baseline"))
        if kind in ("int", "float") and not col.endswith("_id"):
            v = s.dropna().to_numpy(dtype=float)
            lo, hi = np.quantile(v, [0.0005, 0.9995])
            width = hi - lo
            low = float(lo - 0.1 * width)
            if v.min() >= 0:
                low = max(0.0, low)  # never negative in the baseline: stays non-negative
            rules.append(
                Rule(
                    "range",
                    col,
                    {"min": low, "max": float(hi + 0.5 * width), "max_outside": 0.002},
                    "99.9% of baseline values, widened; up to 0.2% outside allowed",
                )
            )
            edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
            loo = []
            for i, b in enumerate(baseline):
                rest = np.concatenate([x[col].dropna().to_numpy(dtype=float) for j, x in enumerate(baseline) if j != i])
                loo.append(_psi(_num_hist(rest, edges), _num_hist(b[col].dropna().to_numpy(dtype=float), edges)))
            rules.append(
                Rule(
                    "drift_numeric",
                    col,
                    {"edges": edges.tolist(), "base": _num_hist(v, edges).tolist(), "max_psi": round(max(0.05, 3 * max(loo)), 4)},
                    f"distribution (PSI) within 3x the largest day-to-day change in the baseline ({max(loo):.4f})",
                )
            )
        if kind == "string":
            nonnull = s.dropna().astype(str)
            if nonnull.str.match(EMAIL).mean() >= 0.99:
                rules.append(Rule("pattern", col, {"regex": EMAIL.pattern, "max_mismatch": 0.005}, "looks like an email address"))
            elif nonnull.nunique() <= 50:
                freq = nonnull.value_counts(normalize=True)
                cats = sorted(freq[freq >= 0.0005].index.tolist())
                rules.append(Rule("allowed_values", col, {"values": cats, "max_unknown": 0.003}, f"{len(cats)} known values"))
                loo = []
                for i, b in enumerate(baseline):
                    rest = pd.concat([x[col] for j, x in enumerate(baseline) if j != i]).dropna()
                    loo.append(_psi(_cat_hist(rest, cats), _cat_hist(b[col].dropna(), cats)))
                rules.append(
                    Rule(
                        "drift_categorical",
                        col,
                        {"values": cats, "base": _cat_hist(nonnull, cats).tolist(), "max_psi": round(max(0.02, 3 * max(loo)), 4)},
                        f"category mix (PSI) within 3x the largest day-to-day change ({max(loo):.4f})",
                    )
                )
        if kind == "datetime":
            rules.append(Rule("freshness", col, {"min_share_on_batch_day": 0.99}, "rows are dated on the batch's day"))
    cats = [c for c in pooled.columns if _kind(pooled[c]) == "string" and pooled[c].nunique() <= 50]
    for a in cats:
        for b in cats:
            if a != b:
                pairs = pooled[[a, b]].dropna().astype(str)
                top = pairs.groupby(a)[b].agg(lambda x: x.value_counts().index[0])
                agree = (pairs[b] == pairs[a].map(top)).mean()
                if agree >= 0.999 and pairs[b].nunique() > 1 and pairs[a].nunique() > pairs[b].nunique() - 1:
                    rules.append(
                        Rule(
                            "depends_on",
                            b,
                            {"source": a, "mapping": top.to_dict(), "max_mismatch": 0.002},
                            f"{b} is determined by {a} in {agree:.2%} of baseline rows",
                        )
                    )
    return rules


def propose_naive(baseline: list[pd.DataFrame]) -> list[Rule]:
    pooled = pd.concat(baseline, ignore_index=True)
    rules = [Rule("schema", "*", {"columns": {c: _kind(pooled[c]) for c in pooled.columns}})]
    for col in pooled.columns:
        s = pooled[col]
        if s.notna().all():
            rules.append(Rule("max_null_rate", col, {"max": 0.0}))
        kind = _kind(s)
        if kind == "int" and col.endswith("_id") and s.is_unique:
            rules.append(Rule("unique", col))
        if kind in ("int", "float") and not col.endswith("_id"):
            rules.append(Rule("range", col, {"min": float(s.min()), "max": float(s.max()), "max_outside": 0.0}))
        if kind == "string" and s.nunique() <= 50:
            rules.append(Rule("allowed_values", col, {"values": sorted(s.dropna().astype(str).unique().tolist()), "max_unknown": 0.0}))
    return rules


def validate(df: pd.DataFrame, rules: list[Rule], batch_day: pd.Timestamp) -> list[Alert]:
    alerts: list[Alert] = []
    for r in rules:
        c, p = r.column, r.params
        if r.kind == "schema":
            want = p["columns"]
            missing = [k for k in want if k not in df.columns]
            extra = [k for k in df.columns if k not in want]
            changed = [k for k in want if k in df.columns and _kind(df[k]) != want[k]]
            if missing or extra or changed:
                col = (missing or changed or extra)[0]
                alerts.append(Alert(r.id, col, f"missing {missing}, new {extra}, type changed {changed}", "the baseline schema"))
            continue
        if r.kind == "row_count":
            if not p["min"] <= len(df) <= p["max"]:
                alerts.append(Alert(r.id, "__rows__", f"{len(df)} rows", f"{p['min']}-{p['max']}"))
            continue
        if c not in df.columns:
            continue  # reported by the schema rule
        s = df[c]
        if r.kind == "max_null_rate":
            rate = s.isna().mean()
            if rate > p["max"]:
                alerts.append(Alert(r.id, c, f"{rate:.2%} null", f"at most {p['max']:.2%}"))
        elif r.kind == "unique":
            dup = s.duplicated().mean()
            if dup > 0:
                alerts.append(Alert(r.id, c, f"{dup:.2%} duplicated", "no duplicates"))
        elif r.kind == "range":
            v = pd.to_numeric(s, errors="coerce").dropna()
            out = ((v < p["min"]) | (v > p["max"])).mean() if len(v) else 0.0
            if out > p["max_outside"]:
                alerts.append(Alert(r.id, c, f"{out:.2%} outside {p['min']:.2f}..{p['max']:.2f}", f"at most {p['max_outside']:.2%}"))
        elif r.kind == "drift_numeric":
            arr = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
            if len(arr):
                psi = _psi(np.array(p["base"]), _num_hist(arr, np.array(p["edges"])))
                if psi > p["max_psi"]:
                    alerts.append(Alert(r.id, c, f"PSI {psi:.3f}", f"at most {p['max_psi']}"))
        elif r.kind == "allowed_values":
            v = s.dropna().astype(str)
            unknown = (~v.isin(p["values"])).mean() if len(v) else 0.0
            if unknown > p["max_unknown"]:
                ex = v[~v.isin(p["values"])].value_counts().index[:3].tolist()
                alerts.append(Alert(r.id, c, f"{unknown:.2%} unknown values, e.g. {ex}", f"at most {p['max_unknown']:.2%}"))
        elif r.kind == "drift_categorical":
            psi = _psi(np.array(p["base"]), _cat_hist(s.dropna(), p["values"]))
            if psi > p["max_psi"]:
                alerts.append(Alert(r.id, c, f"PSI {psi:.3f}", f"at most {p['max_psi']}"))
        elif r.kind == "pattern":
            v = s.dropna().astype(str)
            bad = (~v.str.match(p["regex"])).mean() if len(v) else 0.0
            if bad > p["max_mismatch"]:
                alerts.append(Alert(r.id, c, f"{bad:.2%} do not match", f"at most {p['max_mismatch']:.2%}"))
        elif r.kind == "freshness":
            ts = pd.to_datetime(s, errors="coerce")
            share = ((ts >= batch_day) & (ts < batch_day + pd.Timedelta(days=1))).mean()
            if share < p["min_share_on_batch_day"]:
                alerts.append(Alert(r.id, c, f"{share:.2%} dated on {batch_day.date()}", f"at least {p['min_share_on_batch_day']:.0%}"))
        elif r.kind == "depends_on" and p["source"] in df.columns:
            pairs = df[[p["source"], c]].dropna().astype(str)
            expected = pairs[p["source"]].map(p["mapping"])
            known = expected.notna()
            bad = (pairs.loc[known, c] != expected[known]).mean() if known.any() else 0.0
            if bad > p["max_mismatch"]:
                alerts.append(Alert(r.id, c, f"{bad:.2%} inconsistent with {p['source']}", f"at most {p['max_mismatch']:.2%}"))
    return alerts
