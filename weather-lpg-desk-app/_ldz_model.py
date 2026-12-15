"""US L48 gas-demand sensitivity model (winter) — HDD → MMcf/d.  [BETA, behind a flag]

Pure pandas/numpy (no Streamlit, no Databricks) so the offline fit script
(fit_ldz_model.py) and the dashboard share exactly the same feature code.

Model (fitted offline, coefficients stored in ldz_model.json):

    demand_t = b0
             + Σ_p  a_p · S_p,t                    # per-PADD thermal-inertia HDD
             + Σ_p  c_p · max(S_p,t − k_p, 0)      # optional per-PADD hinge: a_p applies to min(S,k_p),
                                                   # c_p to the part above the knot (both slopes >= 0)
             + d_wd · weekday_t + d_hol · non_holiday_t + g · trend_t

where S_p,t is an exponentially-smoothed HDD for PADD p (half-life chosen by
CV; 0 = raw same-day HDD). The model is additive across PADDs, so a run-over-run
change in demand splits *exactly* into per-PADD contributions. Weekday /
holiday / trend terms are identical between two runs of the same dates, so they
cancel in the change — they exist to keep the HDD coefficients clean when fitting.

Scope: Oct–Mar only (the HDD history the model is fitted on). Outside the
heating season the page shows a notice instead of numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).parent / "ldz_model.json"
TREND_ORIGIN = pd.Timestamp("2012-01-01")


# ─── Feature construction (shared with fit_ldz_model.py) ──────────────────────────

def smooth_hdd(hdd_wide: pd.DataFrame, half_life_days: float) -> pd.DataFrame:
    """Per-PADD exponentially-weighted HDD ('thermal inertia'). 0 → no smoothing."""
    hdd_wide = hdd_wide.sort_index().asfreq("D")
    if half_life_days <= 0:
        return hdd_wide
    return hdd_wide.ewm(halflife=half_life_days, adjust=False, ignore_na=True).mean()


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays(dates.min(), dates.max())
    return pd.DataFrame({
        "weekday": (dates.dayofweek < 5).astype(float),
        "non_holiday": (~dates.isin(hol)).astype(float),
        "trend": (dates - TREND_ORIGIN).days.to_numpy() / 365.25,
    }, index=dates)


def build_features(hdd_wide: pd.DataFrame, half_life_days: float,
                   knots: dict[str, float] | None) -> pd.DataFrame:
    """Design matrix (without intercept). Columns: hdd:<padd> (min(S,knot) if knotted), hinge:<padd> (S above knot), weekday, non_holiday, trend."""
    s = smooth_hdd(hdd_wide, half_life_days)
    cols = {}
    for p in s.columns:
        k = (knots or {}).get(p)
        if k is None:
            cols[f"hdd:{p}"] = s[p]
        else:                       # continuous 2-slope curve: slope below k, slope above k (both >= 0)
            cols[f"hdd:{p}"] = s[p].clip(upper=k)
            cols[f"hinge:{p}"] = (s[p] - k).clip(lower=0.0)
    X = pd.DataFrame(cols, index=s.index)
    return pd.concat([X, calendar_features(s.index)], axis=1)


# ─── Model object ─────────────────────────────────────────────────────────────────

class LdzModel:
    def __init__(self, spec: dict):
        self.spec = spec
        self.half_life = float(spec["half_life_days"])
        self.knots = spec.get("knots") or {}
        self.features = spec["features"]
        self.coef = pd.Series(spec["coef"], dtype=float)
        self.intercept = float(spec["intercept"])
        self.padds = spec["padds"]

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> "LdzModel | None":
        p = Path(path)
        if not p.exists():
            return None
        return cls(json.loads(p.read_text(encoding="utf-8")))

    def design(self, hdd_wide: pd.DataFrame) -> pd.DataFrame:
        X = build_features(hdd_wide[self.padds], self.half_life, self.knots)
        return X.reindex(columns=self.features)

    def predict(self, hdd_wide: pd.DataFrame) -> pd.Series:
        X = self.design(hdd_wide)
        return (X @ self.coef.reindex(self.features)) + self.intercept

    def padd_contribution(self, hdd_wide: pd.DataFrame) -> pd.DataFrame:
        """Per-PADD part of the prediction (hdd + hinge terms), MMcf/d. Exact (additive model)."""
        X = self.design(hdd_wide)
        out = {}
        for p in self.padds:
            cols = [c for c in (f"hdd:{p}", f"hinge:{p}") if c in self.features]
            out[p] = X[cols] @ self.coef.reindex(cols)
        return pd.DataFrame(out)


# ─── Run-over-run change (what the dashboard shows) ───────────────────────────────

def _run_frame(season_df: pd.DataFrame, run_df: pd.DataFrame, rank: int, padds: list[str]) -> pd.DataFrame:
    """Daily HDD (date × PADD) for one run: ERA5 actuals up to the run's first
    forecast date (seeds the smoothing) followed by that run's forecast."""
    r = run_df[run_df["run_rank"] == rank]
    first = r["delivery_date"].min()
    act = season_df[season_df["model_label"].str.contains("Actual", na=False) & (season_df["delivery_date"] < first)]
    both = pd.concat([act[["padd_region", "delivery_date", "daily_hdd"]],
                      r[["padd_region", "delivery_date", "daily_hdd"]]])
    wide = both.pivot_table(index="delivery_date", columns="padd_region", values="daily_hdd", aggfunc="last")
    return wide.reindex(columns=padds).sort_index()


def run_demand_change(model: LdzModel, season_df: pd.DataFrame, run_df: pd.DataFrame,
                      windows: list[tuple[str, int, int]], total_label: str = "Total") -> pd.DataFrame:
    """Modelled demand change between consecutive model runs (newer − older).

    Returns long rows: pair, window, series ('US L48' or a PADD), change_mmcfd
    (mean daily change over the window, MMcf/d), n_days. Only dates covered by
    every run are used, windows counted from the latest run's first date —
    the same convention as the HDD run-comparison boxes.
    """
    cols = ["pair", "window", "series", "change_mmcfd", "n_days"]
    runs = run_df.dropna(subset=["run_rank", "delivery_date", "daily_hdd"])
    if runs.empty or season_df.empty:
        return pd.DataFrame(columns=cols)
    ranks = sorted(int(r) for r in runs["run_rank"].unique())
    labels = runs.drop_duplicates("run_rank").set_index("run_rank")["run_label"]
    common = set.intersection(*[set(g["delivery_date"]) for _, g in runs.groupby("run_rank")])
    anchor = runs.loc[runs["run_rank"] == ranks[0], "delivery_date"].min()
    days = sorted(d for d in common if d >= anchor)
    if not days:
        return pd.DataFrame(columns=cols)
    idx = pd.DatetimeIndex(days)
    offset = pd.Series((idx - anchor).days, index=idx)

    contrib = {}
    for rk in ranks:
        wide = _run_frame(season_df, run_df, rk, model.padds)
        contrib[rk] = model.padd_contribution(wide).reindex(idx)

    max_day = max(hi for _, _, hi in windows)
    spans = list(windows) + [(total_label, 0, max_day)]
    rows = []
    for newer, older in zip(ranks[:-1], ranks[1:]):
        delta = contrib[newer] - contrib[older]
        delta["US L48"] = delta.sum(axis=1)
        pair = f"{labels[newer]} vs {labels[older]}"
        for label, lo, hi in spans:
            sel = delta[(offset >= lo) & (offset <= hi)]
            if sel.empty:
                continue
            for series, v in sel.mean().items():
                rows.append((pair, label, series, float(v), len(sel)))
    return pd.DataFrame(rows, columns=cols)
