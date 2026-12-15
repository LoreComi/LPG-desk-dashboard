"""Offline fit of the US L48 HDD → gas-demand model. Writes ldz_model.json (+ ldz_model_report.csv).

Run from this folder on a machine with the Databricks CLI logged in:

    python fit_ldz_model.py                      # profile from DATABRICKS_CONFIG_PROFILE (default 'DEFAULT')
    DATABRICKS_CONFIG_PROFILE=lorenzocomi python fit_ldz_model.py

Inputs
  dna_snbx_weather.lseg.us_gas_demand_actuals     daily L48 total demand, MMcf/d (2008→)
  dna_snbx_weather.lpg_desk.hdd_season_history    daily per-PADD HDD, Oct–Mar winters (2011→)

Selection: expanding-window cross-validation by winter (test winters 2019-20 … latest
complete), choosing the smoothing half-life and whether a per-PADD hinge helps. The
criterion is the 5-day-change error (y_t − y_{t−5}) because that is what the dashboard
reports (a change between runs), not the absolute demand level. Hinge is kept only if it
beats the plain linear model on that criterion.

Back-test of run-over-run revisions (option D) is NOT possible from history: hdd_run_comparison
keeps only the latest snapshot and no archive of past HDD forecasts exists. The CV above
tests the HDD→demand mapping on realised weather instead; see README section in the report.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from _ldz_model import MODEL_PATH, build_features

HERE = Path(__file__).parent
PROFILE = os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT")
WAREHOUSE_ID = os.environ.get("DATABRICKS_WAREHOUSE_ID", "2f4ff6b7c65abb1a")  # spoke_snbx_general_sql_warehouse
RECENCY_HALF_LIFE_YEARS = 5.0
HALF_LIFE_GRID = [0.0, 1.0, 2.0, 3.0]
KNOT_QUANTILES = [None, 0.5, 0.75]
FIRST_TEST_SEASON = 2019


def q(sql: str) -> pd.DataFrame:
    body = json.dumps({"warehouse_id": WAREHOUSE_ID, "statement": sql, "wait_timeout": "50s", "format": "JSON_ARRAY"})
    out = subprocess.run(["databricks", "api", "post", "/api/2.0/sql/statements", "-p", PROFILE, "--json", body],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    while d["status"]["state"] in ("PENDING", "RUNNING"):
        time.sleep(3)
        d = json.loads(subprocess.run(["databricks", "api", "get", f"/api/2.0/sql/statements/{d['statement_id']}",
                                       "-p", PROFILE], capture_output=True, text=True, check=True).stdout)
    if d["status"]["state"] != "SUCCEEDED":
        raise RuntimeError(d["status"])
    cols = [c["name"] for c in d["manifest"]["schema"]["columns"]]
    rows = list(d["result"].get("data_array", []))
    # large results come in chunks — follow them all (the first response holds only chunk 0)
    nxt = d["result"].get("next_chunk_index")
    while nxt is not None:
        ch = json.loads(subprocess.run(["databricks", "api", "get",
                                        f"/api/2.0/sql/statements/{d['statement_id']}/result/chunks/{nxt}",
                                        "-p", PROFILE], capture_output=True, text=True, check=True).stdout)
        rows += ch.get("data_array", [])
        nxt = ch.get("next_chunk_index")
    total = d["manifest"].get("total_row_count")
    if total is not None and len(rows) != int(total):
        raise RuntimeError(f"fetched {len(rows)} rows, expected {total}")
    return pd.DataFrame(rows, columns=cols)


def load() -> tuple[pd.DataFrame, pd.Series]:
    h = q("SELECT padd_region p, delivery_date d, daily_hdd h FROM dna_snbx_weather.lpg_desk.hdd_season_history")
    h["d"] = pd.to_datetime(h["d"]); h["h"] = pd.to_numeric(h["h"])
    hdd = h.pivot(index="d", columns="p", values="h").sort_index()
    a = q("SELECT value_date d, demand_mmcf y FROM dna_snbx_weather.lseg.us_gas_demand_actuals WHERE value_date >= '2011-10-01'")
    a["d"] = pd.to_datetime(a["d"]); a["y"] = pd.to_numeric(a["y"])
    return hdd, a.set_index("d")["y"].sort_index()


def season_of(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.where(idx.month >= 10, idx.year, idx.year - 1)


def fit_wls(X: pd.DataFrame, y: pd.Series, w: np.ndarray, hinge_cols: list[str]):
    """Weighted LS, all slope coefs >= 0 (physically: more HDD never lowers demand), intercept free."""
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    lb = np.array([-np.inf] + [0.0] * len(X.columns))
    ub = np.full(len(lb), np.inf)
    sw = np.sqrt(w)
    res = lsq_linear(A * sw[:, None], y.to_numpy() * sw, bounds=(lb, ub))
    return res.x[0], pd.Series(res.x[1:], index=X.columns)


def recency_w(idx: pd.DatetimeIndex) -> np.ndarray:
    age = (idx.max() - idx).days / 365.25
    return np.asarray(0.5 ** (np.asarray(age) / RECENCY_HALF_LIFE_YEARS), dtype=float)


def make_xy(hdd, y, hl, knots):
    X = build_features(hdd, hl, knots).dropna()
    yy = y.reindex(X.index).dropna()
    X = X.loc[yy.index]
    X = X[hdd.reindex(X.index).notna().all(axis=1)]
    return X, yy.loc[X.index]


def knots_from(hdd, hl, q_):
    if q_ is None:
        return {}
    s = build_features(hdd, hl, None)[[f"hdd:{p}" for p in hdd.columns]].dropna()
    return {c.split(":", 1)[1]: float(s[c].quantile(q_)) for c in s.columns}


def cv(hdd, y, hl, q_):
    seasons = sorted(set(season_of(y.index)))
    rows = []
    for ts in [s for s in seasons if FIRST_TEST_SEASON <= s < seasons[-1] or (s == seasons[-1] and (season_of(y.index) == s).sum() > 120)]:
        tr_mask = season_of(y.index) < ts
        te_mask = season_of(y.index) == ts
        knots = knots_from(hdd[hdd.index < f"{ts}-10-01"], hl, q_)
        X, yy = make_xy(hdd, y, hl, knots)
        s_all = season_of(X.index)
        Xtr, ytr, Xte, yte = X[s_all < ts], yy[s_all < ts], X[s_all == ts], yy[s_all == ts]
        if len(Xte) < 60 or len(Xtr) < 500:
            continue
        hc = [c for c in X.columns if c.startswith("hinge:")]
        b0, coef = fit_wls(Xtr, ytr, recency_w(Xtr.index), hc)
        p = pd.Series(b0 + Xte.to_numpy() @ coef.to_numpy(), index=Xte.index)
        d5 = (yte - yte.shift(5)).dropna(); p5 = (p - p.shift(5)).dropna()
        d1 = yte.diff().dropna(); p1 = p.diff().dropna()
        rows.append(dict(season=ts, level_mae=(yte - p).abs().mean(),
                         mae_d1=(d1 - p1).abs().mean(), mae_d5=(d5 - p5).abs().mean(),
                         corr_d5=d5.corr(p5), naive_d5=d5.abs().mean()))
    return pd.DataFrame(rows)


def main():
    hdd, y = load()
    padds = list(hdd.columns)
    results = []
    for hl in HALF_LIFE_GRID:
        for q_ in KNOT_QUANTILES:
            r = cv(hdd, y, hl, q_)
            results.append(dict(half_life=hl, hinge_q=q_, n_test_seasons=len(r),
                                level_mae=r.level_mae.mean(), mae_d1=r.mae_d1.mean(), mae_d5=r.mae_d5.mean(),
                                corr_d5=r.corr_d5.mean(), zero_change_mae_d5=r.naive_d5.mean()))
            print(results[-1])
    rep = pd.DataFrame(results).sort_values("mae_d5")
    best_lin = rep[rep.hinge_q.isna()].iloc[0]
    best_any = rep.iloc[0]
    # hinge must beat the best linear by >2% on the 5-day-change criterion to be kept
    use = best_any if (not pd.isna(best_any.hinge_q) and best_any.mae_d5 < 0.98 * best_lin.mae_d5) else best_lin
    hl, q_ = float(use.half_life), (None if pd.isna(use.hinge_q) else float(use.hinge_q))
    print(f"\nChosen: half_life={hl}d hinge_q={q_}  (best linear mae_d5={best_lin.mae_d5:.0f}, best any={best_any.mae_d5:.0f})")

    knots = knots_from(hdd, hl, q_)
    X, yy = make_xy(hdd, y, hl, knots)
    hc = [c for c in X.columns if c.startswith("hinge:")]
    b0, coef = fit_wls(X, yy, recency_w(X.index), hc)
    fitted = b0 + X.to_numpy() @ coef.to_numpy()
    resid = yy.to_numpy() - fitted

    spec = dict(
        version=1, fitted_on=pd.Timestamp.today().strftime("%Y-%m-%d"),
        target="LSEG US L48 total gas demand (MMcf/d)", padds=padds,
        half_life_days=hl, knots=knots, features=list(X.columns),
        coef={k: float(v) for k, v in coef.items()}, intercept=float(b0),
        n_obs=int(len(X)), fit_start=str(X.index.min().date()), fit_end=str(X.index.max().date()),
        in_sample_r2=float(1 - resid.var() / yy.var()), in_sample_mae=float(np.abs(resid).mean()),
        cv=dict(criterion="mean 5-day-change MAE over expanding-window winter CV",
                chosen=use.to_dict(), best_linear=best_lin.to_dict(), grid=rep.to_dict("records")),
    )
    MODEL_PATH.write_text(json.dumps(spec, indent=2, default=float), encoding="utf-8")
    rep.to_csv(HERE / "ldz_model_report.csv", index=False)
    print("\nPer-PADD sensitivity (MMcf/d per +1 smoothed HDD, linear part):")
    print({p: round(spec["coef"][f"hdd:{p}"]) for p in padds})
    print("weekday:", round(spec["coef"]["weekday"]), "non_holiday:", round(spec["coef"]["non_holiday"]),
          "trend/yr:", round(spec["coef"]["trend"]), "| R2", round(spec["in_sample_r2"], 3))
    print(f"Wrote {MODEL_PATH}")


if __name__ == "__main__":
    main()
