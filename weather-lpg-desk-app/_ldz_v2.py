"""US L48 gas-demand model, v2 — gas-weighted city temperatures from Meteomatics.  [BETA]

Differences from v1 (_ldz_model.py, PADD-box HDD):
  * Temperature comes straight from dna_prod_silver.meteomatics at ~50 gas-weighted city
    grid points (_ldz_cities.py) instead of PADD bounding-box averages.
  * Every 24 h Meteomatics value is treated as the mean of the 24 h BEFORE its timestamp
    (see TS_IS_WINDOW_END) and re-gridded onto a fixed US day by hour overlap. ERA5 stamps
    are 00Z / 06Z / 23Z depending on vintage; EC-ens stamps sit at the request time
    (~07:18Z or ~19:18Z), so without this a 07Z run and a 19Z run describe days 12 h apart.
    (v1 / the refresh job label each value by the UTC date of its stamp: about a day late,
    and the 19Z runs half a day off the 07Z runs.)
  * Heating = gas-weighted HDD per census region (hinge curve), cooling = power-weighted
    CDD (summer power burn) → the model is year-round, not winter-only.
  * Calendar: day-of-week dummies, federal holidays, Christmas–New-Year window, annual
    Fourier terms, trend. All cancel between two runs of the same dates.

Pure pandas/numpy, shared by fit_ldz_v2.py and the dashboard.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from _ldz_cities import CITY_DF, REGIONS

MODEL_PATH = Path(__file__).parent / "ldz_model_v2.json"
TREND_ORIGIN = pd.Timestamp("2012-01-01")
HDD_BASE = 18.0
CDD_BASE = 18.0
DAY = pd.Timedelta(days=1)


# ─── 1. Windows → fixed days ──────────────────────────────────────────────────────

#   Meteomatics 24 h parameters (t_mean_2m_24h) are stamped at the END of their window,
#   but the DnA ingestion stores that stamp as delivery_start. Fitting demand on both LSEG
#   and Platts (independent vendors) confirms it: the fit is best when each value is treated
#   as the mean of the 24 h *before* the stamp. Days start at 12Z (≈ 6 am Central), the
#   empirical optimum (flat between ~09Z and 12Z, close to the 9 am CT gas day).
TS_IS_WINDOW_END = True
DAY_START_HOUR_UTC = 12.0


def regrid_windows(df: pd.DataFrame, boundary_hour_utc: float = DAY_START_HOUR_UTC,
                   ts_is_window_end: bool = TS_IS_WINDOW_END, window_h: float = 24.0,
                   min_cover_h: float = 23.0) -> pd.DataFrame:
    """Re-grid rolling 24 h means onto days [D + b, D + 1 + b) UTC by hour overlap.

    df: columns lat, lon, ts (Meteomatics delivery_start, tz-naive UTC), t (+ key cols).
    Returns key cols, day, t for days covered >= min_cover_h hours.
    """
    keys = [c for c in df.columns if c not in ("ts", "t")]
    ts = pd.to_datetime(df["ts"]).dt.tz_localize(None) if getattr(df["ts"].dtype, "tz", None) else pd.to_datetime(df["ts"])
    if ts_is_window_end:
        ts = ts - pd.Timedelta(hours=window_h)       # → true window start
    b = pd.Timedelta(hours=boundary_hour_utc)
    start = ts - b                                   # shift so day boundaries fall on midnight
    d0 = start.dt.floor("D")
    h0 = ((d0 + DAY) - start).dt.total_seconds() / 3600.0
    h0 = h0.clip(upper=window_h)
    h1 = window_h - h0
    base = df[keys].copy()
    a = base.assign(day=d0, w=h0.to_numpy(), v=df["t"].to_numpy() * h0.to_numpy())
    c = base.assign(day=d0 + DAY, w=h1.to_numpy(), v=df["t"].to_numpy() * h1.to_numpy())
    both = pd.concat([a, c])
    both = both[both["w"] > 0]
    g = both.groupby(keys + ["day"], as_index=False)[["w", "v"]].sum()
    g = g[g["w"] >= min_cover_h]
    g["t"] = g["v"] / g["w"]
    return g.drop(columns=["w", "v"])


# ─── 2. Daily city temperatures → weighted indices ────────────────────────────────

def city_indices(daily: pd.DataFrame, extra_keys: list[str] | None = None) -> pd.DataFrame:
    """daily: lat, lon, day, t (+ extra_keys) → per day: hdd_<region>, hdd_us, cdd_us, t_us.

    HDD/CDD are computed per city and then weighted (not HDD of an averaged temperature).
    """
    extra_keys = extra_keys or []
    pts = CITY_DF.copy()
    m = daily.merge(pts, on=["lat", "lon"], how="inner")
    m["hdd"] = (HDD_BASE - m["t"]).clip(lower=0)
    m["cdd"] = (m["t"] - CDD_BASE).clip(lower=0)
    k = extra_keys + ["day"]

    def wavg(frame, val, w):
        num = (frame[val] * frame[w]).groupby([frame[c] for c in k]).sum()
        den = frame[w].groupby([frame[c] for c in k]).sum()
        return num / den

    out = {"hdd_us": wavg(m, "hdd", "hdd_w"), "cdd_us": wavg(m, "cdd", "cdd_w"), "t_us": wavg(m, "t", "hdd_w")}
    for r in REGIONS:
        sub = m[m["region"] == r]
        out[f"hdd_{r}"] = wavg(sub, "hdd", "hdd_w")
    res = pd.DataFrame(out)
    # a day is only usable when every city reported (otherwise the weights shift)
    n = m.groupby(k)["city"].nunique()
    return res[n.reindex(res.index) >= len(pts) - 1]


# ─── 3. Features ──────────────────────────────────────────────────────────────────

def calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays(dates.min() - DAY, dates.max() + DAY)
    doy = dates.dayofyear.to_numpy()
    md = dates.month * 100 + dates.day
    cal = {f"dow_{i}": (dates.dayofweek == i).astype(float) for i in range(1, 7)}   # Monday = base
    cal["holiday"] = dates.isin(hol).astype(float)
    cal["xmas_ny"] = ((md >= 1224) | (md <= 101)).astype(float)
    cal["bridge"] = (dates.isin(hol + DAY) & (dates.dayofweek == 4)).astype(float)  # e.g. Thanksgiving Friday
    for k in (1, 2):
        cal[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        cal[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    cal["trend"] = (dates - TREND_ORIGIN).days.to_numpy() / 365.25
    return pd.DataFrame(cal, index=dates)


def weather_features(ind: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Weather part of the design matrix (all columns get coefficients >= 0)."""
    ind = ind.sort_index()
    cols = {}
    heat = [f"hdd_{r}" for r in REGIONS] if spec["heating"] == "regional" else ["hdd_us"]
    for h in heat:
        k = spec["knots"].get(h)
        if k is None:
            cols[f"w:{h}"] = ind[h]
        else:
            cols[f"w:{h}"] = ind[h].clip(upper=k)
            cols[f"w:{h}:above"] = (ind[h] - k).clip(lower=0)
        for lag in range(1, spec.get("lags", 0) + 1):
            cols[f"w:{h}:lag{lag}"] = ind[h].shift(lag)
    if spec.get("cooling", True):
        kc = spec["knots"].get("cdd_us")
        cols["w:cdd_us"] = ind["cdd_us"] if kc is None else ind["cdd_us"].clip(upper=kc)
        if kc is not None:
            cols["w:cdd_us:above"] = (ind["cdd_us"] - kc).clip(lower=0)
    return pd.DataFrame(cols, index=ind.index)


def design(ind: pd.DataFrame, spec: dict) -> pd.DataFrame:
    W = weather_features(ind, spec)
    return pd.concat([W, calendar(W.index)], axis=1)


def group_of(col: str) -> str:
    """Which output series a weather column contributes to."""
    if not col.startswith("w:"):
        return "calendar"
    name = col.split(":")[1]
    if name == "cdd_us":
        return "Power burn (CDD)"
    return "US heating" if name == "hdd_us" else name.replace("hdd_", "")


# ─── 4. Model ─────────────────────────────────────────────────────────────────────

class LdzModelV2:
    def __init__(self, spec: dict):
        self.spec = spec
        self.coef = pd.Series(spec["coef"], dtype=float)
        self.intercept = float(spec["intercept"])
        self.features = spec["features"]

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> "LdzModelV2 | None":
        p = Path(path)
        return cls(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None

    def X(self, ind: pd.DataFrame) -> pd.DataFrame:
        return design(ind, self.spec).reindex(columns=self.features)

    def predict(self, ind: pd.DataFrame) -> pd.Series:
        return self.X(ind) @ self.coef.reindex(self.features) + self.intercept

    def contributions(self, ind: pd.DataFrame) -> pd.DataFrame:
        X = self.X(ind)
        parts = X * self.coef.reindex(self.features)
        return parts.T.groupby([group_of(c) for c in parts.columns]).sum().T


def run_changes(model: LdzModelV2, hist_ind: pd.DataFrame, run_inds: dict[int, pd.DataFrame],
                labels: dict[int, str], windows: list[tuple[str, int, int]],
                total_label: str = "Total", start_day: pd.Timestamp | None = None) -> pd.DataFrame:
    """Newer-minus-older modelled demand per window, by contribution group.

    hist_ind: indices that seed the lag terms before each run starts (ERA5, gap-filled with
    the oldest run so the seed is identical for every run and cancels in the change);
    run_inds: rank → indices for that run (rank 1 = latest). Only days every run covers are
    compared; windows are counted from `start_day` (default: the latest run's first day).
    Returns pair, window, series, change_mmcfd (mean per day), n_days.
    """
    cols = ["pair", "window", "series", "change_mmcfd", "n_days"]
    ranks = sorted(run_inds)
    if len(ranks) < 2:
        return pd.DataFrame(columns=cols)
    common = set.intersection(*[set(run_inds[r].index) for r in ranks])
    anchor = start_day if start_day is not None else run_inds[ranks[0]].index.min()
    days = pd.DatetimeIndex(sorted(d for d in common if d >= anchor))
    if days.empty:
        return pd.DataFrame(columns=cols)
    contrib = {}
    for r in ranks:
        full = pd.concat([hist_ind[hist_ind.index < run_inds[r].index.min()], run_inds[r]]).sort_index()
        full = full[~full.index.duplicated(keep="last")]
        c = model.contributions(full).reindex(days)
        contrib[r] = c.drop(columns=["calendar"], errors="ignore")
    offset = pd.Series((days - anchor).days, index=days)
    spans = list(windows) + [(total_label, 0, max(hi for _, _, hi in windows))]
    rows = []
    for newer, older in zip(ranks[:-1], ranks[1:]):
        d = contrib[newer] - contrib[older]
        d["US L48"] = d.sum(axis=1)
        for lab, lo, hi in spans:
            sel = d[(offset >= lo) & (offset <= hi)]
            if sel.empty:
                continue
            for s, v in sel.mean().items():
                rows.append((f"{labels[newer]} vs {labels[older]}", lab, s, float(v), len(sel)))
    return pd.DataFrame(rows, columns=cols)
