"""The data-quality agent as LangGraph graphs.

Onboarding a table (once):

    profile -> propose rules -> [human approves or edits the rules] -> save

Checking every new batch:

    validate -> explain (what broke, where, likely cause, what to do) -> decide: pass | quarantine

Rules are proposed by the profiler; a person approves them through a LangGraph ``interrupt`` (they can
drop rules or loosen tolerances), so nothing an automated proposer invents is enforced unseen. The
explanation step is deterministic by default; with an LLM (Claude through LangChain) it rewrites the
explanation for the data team, given only rule results and column statistics, never raw rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, TypedDict

import pandas as pd
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .rules import Alert, Rule, propose, validate

CAUSES = {
    "schema": "an upstream change to the export (renamed, dropped or retyped column)",
    "row_count": "a partial load or a failed upstream job",
    "max_null_rate": "a field no longer filled in by the source system",
    "unique": "a retried load or a join that multiplies rows",
    "range": "a unit change (for example cents instead of dollars) or a bad default",
    "drift_numeric": "a pricing, currency or unit change affecting many rows at once",
    "allowed_values": "new spellings or codes from a source system",
    "drift_categorical": "a segment (channel, country) missing or over-represented",
    "pattern": "a formatting bug in the source",
    "freshness": "an old file re-delivered, or the job ran on the wrong date",
    "depends_on": "a mapping table out of date, or a default applied wrongly",
}


class Explainer(Protocol):
    def explain(self, alerts: list[dict[str, str]], table: str) -> str: ...


class OnboardState(TypedDict, total=False):
    table: str
    baseline_paths: list[str]
    rules: list[dict[str, Any]]
    approved: bool
    saved_to: str


class CheckState(TypedDict, total=False):
    table: str
    batch_path: str
    batch_day: str
    rules_path: str
    alerts: list[dict[str, str]]
    explanation: str
    decision: str  # "pass" | "quarantine"


def _read(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, parse_dates=["order_ts"])
    return df


def onboarding_graph(rules_dir: Path, checkpointer: Any | None = None) -> Any:
    def profile_and_propose(s: OnboardState) -> OnboardState:
        rules = propose([_read(p) for p in s["baseline_paths"]])
        return {"rules": [r.to_dict() for r in rules]}

    def approve(s: OnboardState) -> OnboardState:
        answer = interrupt({"table": s["table"], "proposed_rules": s["rules"]})
        # The reviewer returns True (accept), False (reject) or an edited list of rules.
        if answer is False:
            return {"approved": False}
        rules = answer if isinstance(answer, list) else s["rules"]
        return {"approved": True, "rules": rules}

    def save(s: OnboardState) -> OnboardState:
        if not s.get("approved"):
            return {}
        rules_dir.mkdir(parents=True, exist_ok=True)
        path = rules_dir / f"{s['table']}.rules.json"
        path.write_text(json.dumps(s["rules"], indent=2, default=str), encoding="utf-8")
        return {"saved_to": str(path)}

    g = StateGraph(OnboardState)
    g.add_node("propose", profile_and_propose)
    g.add_node("approve", approve)
    g.add_node("save", save)
    g.add_edge(START, "propose")
    g.add_edge("propose", "approve")
    g.add_edge("approve", "save")
    g.add_edge("save", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def explain_alerts(alerts: list[Alert], table: str) -> str:
    if not alerts:
        return f"{table}: all checks passed."
    lines = [f"{table}: {len(alerts)} check(s) failed. The batch is quarantined until someone reviews it."]
    for a in alerts:
        kind = a.rule.split(":", 1)[0]
        col = "the row count" if a.column == "__rows__" else f"column '{a.column}'"
        lines.append(f"- {col}: {a.observed} (expected {a.expected}). Likely cause: {CAUSES.get(kind, 'unknown')}.")
    return "\n".join(lines)


def check_graph(explainer: Explainer | None = None) -> Any:
    def validate_node(s: CheckState) -> CheckState:
        rules = [Rule(**r) for r in json.loads(Path(s["rules_path"]).read_text(encoding="utf-8"))]
        alerts = validate(_read(s["batch_path"]), rules, pd.Timestamp(s["batch_day"]))
        return {"alerts": [a.__dict__ for a in alerts]}

    def explain(s: CheckState) -> CheckState:
        alerts = [Alert(**a) for a in s["alerts"]]
        text = explain_alerts(alerts, s["table"])
        if explainer is not None and alerts:
            text = explainer.explain(s["alerts"], s["table"])
        return {"explanation": text, "decision": "quarantine" if alerts else "pass"}

    g = StateGraph(CheckState)
    g.add_node("validate", validate_node)
    g.add_node("explain", explain)
    g.add_edge(START, "validate")
    g.add_edge("validate", "explain")
    g.add_edge("explain", END)
    return g.compile()


class ClaudeExplainer:
    """Optional: Claude rewrites the explanation. It sees rule results only, never rows."""

    def __init__(self, model: str = "claude-opus-5-5") -> None:
        from langchain_anthropic import ChatAnthropic

        self.llm = ChatAnthropic(model=model, max_tokens=1024)  # type: ignore[call-arg]

    def explain(self, alerts: list[dict[str, str]], table: str) -> str:
        msg = self.llm.invoke(
            [
                (
                    "system",
                    "You write short incident notes for a data team. Use only the check results given. "
                    "For each failed check: what is wrong, the likely cause, and the first thing to check.",
                ),
                ("human", f"Table {table}. Failed checks: {json.dumps(alerts)}"),
            ]
        )
        return str(msg.content)
