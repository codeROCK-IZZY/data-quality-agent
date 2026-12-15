"""Synthetic daily batches of an e-commerce orders table, and the corruptions the evaluation injects.

Batches vary the way real ones do: weekday volume, seasonal amounts, a small background rate of missing
emails and refunds. Each corruption knows which column it damages, so detection *and* localisation can
be scored.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

COUNTRIES = {
    "US": ("USD", 0.42, 62.0),
    "CA": ("CAD", 0.08, 70.0),
    "GB": ("GBP", 0.12, 48.0),
    "DE": ("EUR", 0.1, 52.0),
    "FR": ("EUR", 0.07, 50.0),
    "NG": ("NGN", 0.06, 21000.0),
    "IN": ("INR", 0.09, 2400.0),
    "BR": ("BRL", 0.06, 210.0),
}
CHANNELS = (["web", "app", "store"], [0.55, 0.35, 0.10])
STATUS = (["paid", "refunded", "cancelled"], [0.93, 0.04, 0.03])


def batch(day: int, seed: int, base_rows: int = 2000) -> pd.DataFrame:
    """One day of orders. ``day`` counts from 2026-01-01."""
    rng = np.random.default_rng(seed * 1000 + day)
    date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)
    weekday = 1.25 if date.dayofweek >= 5 else 1.0
    n = int(rng.poisson(base_rows * weekday))
    codes = list(COUNTRIES)
    country = rng.choice(codes, size=n, p=[COUNTRIES[c][1] for c in codes])
    scale = np.array([COUNTRIES[c][2] for c in country])
    season = 1 + 0.08 * np.sin(2 * np.pi * day / 365)
    amount = np.round(scale * season * rng.lognormal(0, 0.55, n), 2)
    qty = rng.poisson(1.2, n) + 1
    discount = rng.choice([0, 0, 0, 5, 10, 10, 15, 20, 25, 30, 50], n).astype(float)
    seconds = rng.integers(0, 86400, n)
    ids = 10_000_000 + day * 100_000 + np.arange(n)
    customer = rng.integers(1, 250_000, n)
    users = [f"user{c}@example.{rng.choice(['com', 'org', 'net'])}" for c in customer]
    email = pd.Series(users, dtype="object")
    email[rng.random(n) < 0.004] = None  # guest checkouts without an email
    return pd.DataFrame(
        {
            "order_id": ids,
            "customer_id": customer,
            "order_ts": date + pd.to_timedelta(seconds, unit="s"),
            "country": country,
            "currency": [COUNTRIES[c][0] for c in country],
            "channel": rng.choice(CHANNELS[0], n, p=CHANNELS[1]),
            "amount": amount,
            "quantity": qty,
            "discount_pct": discount,
            "email": email,
            "status": rng.choice(STATUS[0], n, p=STATUS[1]),
        }
    )


@dataclass(frozen=True)
class Corruption:
    name: str
    column: str  # the column a good alert should point at
    apply: Callable[[pd.DataFrame, np.random.Generator], pd.DataFrame]


def _frac(df: pd.DataFrame, rng: np.random.Generator, p: float) -> np.ndarray:
    return rng.random(len(df)) < p


def _nulls(col: str, p: float) -> Callable[[pd.DataFrame, np.random.Generator], pd.DataFrame]:
    def f(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        df = df.copy()
        df[col] = df[col].astype("object")
        df.loc[_frac(df, rng, p), col] = None
        return df

    return f


def _cents(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    m = _frac(df, rng, 0.25)  # one upstream service starts sending cents instead of dollars
    df.loc[m, "amount"] = df.loc[m, "amount"] * 100
    return df


def _typos(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    m = _frac(df, rng, 0.06) & (df["country"] == "US").to_numpy()
    df.loc[m, "country"] = rng.choice(["U.S.", "usa", "United States"], int(m.sum()))
    return df


def _dupes(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return pd.concat([df, df.sample(frac=0.04, random_state=int(rng.integers(1 << 30)))], ignore_index=True)


def _rename(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return df.rename(columns={"amount": "amount_usd"})


def _qty_as_text(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    df["quantity"] = df["quantity"].astype(str) + " pcs"
    return df


def _price_bug(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    df["amount"] = np.round(df["amount"] * 1.35, 2)  # every price 35% too high: no single value is absurd
    return df


def _discount_over_100(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    df.loc[_frac(df, rng, 0.02), "discount_pct"] = 150.0
    return df


def _stale(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    df["order_ts"] = df["order_ts"] - pd.Timedelta(days=3)  # the job re-delivered an old export
    return df


def _bad_emails(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    m = _frac(df, rng, 0.08) & df["email"].notna().to_numpy()
    df.loc[m, "email"] = df.loc[m, "email"].str.replace("@", " at ", regex=False)
    return df


def _currency_mismatch(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    m = _frac(df, rng, 0.05) & (df["country"] == "GB").to_numpy()
    df.loc[m | (_frac(df, rng, 0.03) & (df["country"] == "DE").to_numpy()), "currency"] = "USD"
    return df


def _channel_mix(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    m = (df["channel"] == "app").to_numpy() & _frac(df, rng, 0.9)  # the app's events stop arriving
    kept: pd.DataFrame = df.loc[~m].reset_index(drop=True)
    return kept


def _half_volume(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return df.sample(frac=0.4, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)


CORRUPTIONS: list[Corruption] = [
    Corruption("missing emails (20%)", "email", _nulls("email", 0.20)),
    Corruption("missing amounts (3%)", "amount", _nulls("amount", 0.03)),
    Corruption("amounts in cents for 25% of rows", "amount", _cents),
    Corruption("country spelled differently", "country", _typos),
    Corruption("duplicated orders (4%)", "order_id", _dupes),
    Corruption("column renamed", "amount", _rename),
    Corruption("quantity sent as text", "quantity", _qty_as_text),
    Corruption("every price 35% too high", "amount", _price_bug),
    Corruption("discount above 100% (2%)", "discount_pct", _discount_over_100),
    Corruption("stale data (3 days old)", "order_ts", _stale),
    Corruption("malformed emails (8%)", "email", _bad_emails),
    Corruption("currency does not match country", "currency", _currency_mismatch),
    Corruption("app orders missing", "channel", _channel_mix),
    Corruption("only 40% of rows arrived", "__rows__", _half_volume),
]
