"""Offline fit + validation of the v2 US gas-demand model. Writes ldz_model_v2.json.

    DATABRICKS_CONFIG_PROFILE=<profile> python fit_ldz_v2.py [--cache DIR]

--cache DIR reuses / stores the pulled CSVs (era5_cities, act_all, platts_total, fcst_cities, lseg_fc)
so the fit can be re-run without hitting Databricks.

Steps
  1. ERA5 daily mean 2 m temperature at the ~50 city grid points (_ldz_cities.py), 2008→, from
     dna_prod_silver.meteomatics.temperature; LSEG L48 demand actuals (target); Platts actuals (check).
  2. Timing check: fit quality under different readings of the Meteomatics timestamp / day start.
  3. Expanding-window CV by winter (test winters 2019-20 … 2025-26), winter days and full year.
  4. Back-test of run-over-run revisions on the archived EC-ens runs (winter 2025-26), model fitted
     only on data before 2025-10-01, against LSEG's own ECMWF-ens demand forecast (00Z vs 12Z cycle)
     and against actual demand.
  5. Final fit on everything; coefficients + all performance numbers → ldz_model_v2.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from fit_ldz_model import q
from _ldz_cities import grid_points_sql, REGIONS
from _ldz_v2 import (MODEL_PATH, DAY_START_HOUR_UTC, TS_IS_WINDOW_END, regrid_windows, city_indices, design)

SPEC = dict(heating="regional", hinge_q=0.5, lags=1, cooling=True,
            ts_is_window_end=TS_IS_WINDOW_END, day_start_hour_utc=DAY_START_HOUR_UTC)
RECENCY_HALF_LIFE_YEARS = 5.0
TEST_SEASONS = range(2019, 2026)
BT_CUT = pd.Timestamp("2025-10-01")
BT_END = pd.Timestamp("2026-04-01")
WINDOWS = [("Day 1-4", 1, 4), ("Day 5-9", 5, 9), ("Day 10-13", 10, 13)]
ERA5 = "t_mean_2m_24h_c_ecmwf_era5_p1d"


# ─── data ─────────────────────────────────────────────────────────────────────────

def cached(cache: Path | None, name: str, fn):
    if cache is not None and (cache / name).exists():
        return pd.read_csv(cache / name)
    df = fn()
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache / name, index=False)
    return df


def pull_era5() -> pd.DataFrame:
    pts, parts = grid_points_sql(), []
    for a, b in [("2007-12-01", "2013-01-01"), ("2013-01-01", "2018-01-01"), ("2018-01-01", "2023-01-01"), ("2023-01-01", "2100-01-01")]:
        parts.append(q(f"""SELECT latitude lat, longitude lon, delivery_start ts, value t
            FROM dna_prod_silver.meteomatics.temperature
            WHERE curve_name = '{ERA5}' AND model = 'ecmwf-era5' AND delivery_start >= '{a}' AND delivery_start < '{b}' AND {pts}"""))
    return pd.concat(parts)


def pull_fcst_archive() -> pd.DataFrame:
    """Member-averaged EC-ens runs at the city points: winter 2025-26 (member-level curve) + since Oct 2026."""
    pts, parts = grid_points_sql(), []
    for a, b in [("2025-10-01", "2025-12-01"), ("2025-12-01", "2026-02-01"), ("2026-02-01", "2026-04-01")]:
        parts.append(q(f"""SELECT created_at run_ts, latitude lat, longitude lon, delivery_start ts, AVG(value) t, COUNT(*) n_mem
            FROM dna_prod_silver.meteomatics.temperature_forecast
            WHERE curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d_ensemble' AND model = 'ecmwf-ens'
              AND created_at >= '{a}' AND created_at < '{b}' AND {pts} GROUP BY ALL"""))
    parts.append(q(f"""SELECT created_at run_ts, latitude lat, longitude lon, delivery_start ts, AVG(value) t, COUNT(*) n_mem
        FROM dna_prod_silver.meteomatics.temperature_forecast
        WHERE curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d' AND model = 'ecmwf-ens'
          AND created_at >= '2026-10-01' AND {pts} GROUP BY ALL"""))
    return pd.concat(parts)


def to_utc_naive(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True).dt.tz_localize(None)


# ─── fitting helpers ──────────────────────────────────────────────────────────────

def winter(idx) -> np.ndarray:
    return np.asarray((idx.month >= 10) | (idx.month <= 3))


def recency(idx) -> np.ndarray:
    age = (idx.max() - idx).days.to_numpy() / 365.25
    return 0.5 ** (age / RECENCY_HALF_LIFE_YEARS)


def model_spec(ind: pd.DataFrame, train_end: pd.Timestamp | None, spec: dict = SPEC) -> dict:
    heat = [f"hdd_{r}" for r in REGIONS] if spec["heating"] == "regional" else ["hdd_us"]
    sub = ind if train_end is None else ind[ind.index < train_end]
    sub = sub[winter(sub.index)]
    knots = {} if spec["hinge_q"] is None else {h: float(sub[h].quantile(spec["hinge_q"])) for h in heat}
    return dict(heating=spec["heating"], lags=spec["lags"], cooling=spec["cooling"], knots=knots)


def fit(X: pd.DataFrame, y: pd.Series):
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    lb = np.array([-np.inf] + [0.0 if c.startswith("w:") else -np.inf for c in X.columns])
    sw = np.sqrt(recency(X.index))
    sol = lsq_linear(A * sw[:, None], y.to_numpy() * sw, bounds=(lb, np.full(len(lb), np.inf))).x
    return float(sol[0]), pd.Series(sol[1:], index=X.columns)


def xy(ind, y, mspec):
    X = design(ind, mspec).dropna()
    yy = y.reindex(X.index).dropna()
    return X.loc[yy.index], yy


def metrics(yt: pd.Series, p: pd.Series) -> dict:
    e = yt - p
    s = pd.Series(yt.index, index=yt.index)
    d1, p1 = yt.diff(), p.diff()
    d5, p5 = yt - yt.shift(5), p - p.shift(5)
    ok1 = (s.diff() == pd.Timedelta(days=1)) & d1.notna()
    ok5 = (s.diff(5) == pd.Timedelta(days=5)) & d5.notna()
    return dict(level_mae=float(e.abs().mean()), mape=float((e.abs() / yt).mean() * 100),
                r2=float(1 - (e ** 2).sum() / ((yt - yt.mean()) ** 2).sum()),
                mae_d1=float((d1 - p1)[ok1].abs().mean()), mae_d5=float((d5 - p5)[ok5].abs().mean()),
                corr_d5=float(d5[ok5].corr(p5[ok5])), zero_change_mae_d5=float(d5[ok5].abs().mean()), n=int(len(yt)))


def cv(ind: pd.DataFrame, y: pd.Series, spec: dict = SPEC) -> dict:
    per = []
    for s in TEST_SEASONS:
        start, end = pd.Timestamp(f"{s}-10-01"), pd.Timestamp(f"{s + 1}-10-01")
        mspec = model_spec(ind, start, spec)
        X, yy = xy(ind, y, mspec)
        tr = X.index < start
        if not spec["cooling"]:
            tr &= winter(X.index)
        b0, c = fit(X[tr], yy[tr])
        te = (X.index >= start) & (X.index < end)
        if te.sum() < 60:
            continue
        p = X[te] @ c + b0
        yt = yy[te]
        wm = winter(yt.index)
        row = {"season": f"{s}-{(s + 1) % 100:02d}", "winter": metrics(yt[wm], p[wm])}
        if (~wm).sum() > 60:
            row["year"] = metrics(yt, p)
        per.append(row)
    mean = lambda key: {k: float(np.mean([r[key][k] for r in per if key in r])) for k in per[0]["winter"]}
    return {"per_season": per, "winter": mean("winter"), "year": mean("year")}


# ─── back-test on archived runs ───────────────────────────────────────────────────

def backtest(era: pd.DataFrame, y: pd.Series, fc: pd.DataFrame, lseg: pd.DataFrame) -> dict:
    hist = city_indices(regrid_windows(era[["lat", "lon", "ts", "t"]]))
    mspec = model_spec(hist, BT_CUT)
    X, yy = xy(hist, y, mspec)
    b0, c = fit(X[X.index < BT_CUT], yy[X.index < BT_CUT])
    cols = X.columns

    fc = fc[(fc.run_ts >= BT_CUT) & (fc.run_ts < BT_END)]
    ind = city_indices(regrid_windows(fc[["run_ts", "lat", "lon", "ts", "t"]]), extra_keys=["run_ts"])
    rows = []
    for run, g in ind.groupby(level="run_ts"):
        g = g.droplevel("run_ts")
        full = pd.concat([hist[hist.index < g.index.min()].tail(10), g]).sort_index()
        p = (design(full, mspec).reindex(columns=cols) @ c + b0).reindex(g.index)
        rows.append(pd.DataFrame({"run_ts": run, "cycle": "12Z" if run.hour >= 15 else "00Z",
                                  "run_day": run.floor("D"), "day": g.index,
                                  "lead": (g.index - run.floor("D")).days, "pred": p.to_numpy()}))
    P = pd.concat(rows).dropna().sort_values("run_ts").groupby(["run_day", "cycle", "day"], as_index=False).last()
    L = lseg.assign(cycle=np.where(lseg.forecast_run == "latest", "12Z", "00Z")).rename(
        columns={"forecast_date": "run_day", "value_date": "day", "demand_mmcf": "lseg"})[["run_day", "cycle", "day", "lseg"]]
    M = (P.merge(L, on=["run_day", "cycle", "day"], how="left")
          .merge(y.rename("act"), left_on="day", right_index=True, how="left"))
    M = M[(M.lead >= 1) & (M.lead <= 13)]
    bucket = lambda lead: pd.cut(lead, [0, 4, 9, 13], labels=[w[0] for w in WINDOWS])

    sk = M.dropna(subset=["act", "lseg"]).copy()
    sk["e_ours"], sk["e_lseg"] = sk.act - sk.pred, sk.act - sk.lseg
    skill = {}
    for b, g in sk.groupby(bucket(sk.lead), observed=True):
        skill[b] = dict(mae_ours=float((g.e_ours - g.e_ours.mean()).abs().mean()),
                        mae_lseg=float((g.e_lseg - g.e_lseg.mean()).abs().mean()),
                        bias_ours=float(g.e_ours.mean()), bias_lseg=float(g.e_lseg.mean()), n=int(len(g)))

    piv = M.pivot_table(index=["run_day", "day"], columns="cycle", values=["pred", "lseg", "act"], aggfunc="first").dropna()
    rev = pd.DataFrame({"ours": piv[("pred", "12Z")] - piv[("pred", "00Z")],
                        "lseg": piv[("lseg", "12Z")] - piv[("lseg", "00Z")]})
    rev["lead"] = (rev.index.get_level_values("day") - rev.index.get_level_values("run_day")).days
    big = rev.lseg.abs() > rev.lseg.abs().median()
    win = rev.groupby(level="run_day")[["ours", "lseg"]].mean()
    by_lead = {b: dict(corr=float(g.ours.corr(g.lseg)), sign_agree=float((np.sign(g.ours) == np.sign(g.lseg)).mean()),
                       mean_abs_ours=float(g.ours.abs().mean()), mean_abs_lseg=float(g.lseg.abs().mean()), n=int(len(g)))
               for b, g in rev.groupby(bucket(rev.lead), observed=True)}
    return dict(
        period=f"{BT_CUT.date()} → {(BT_END - pd.Timedelta(days=1)).date()}", fitted_before=str(BT_CUT.date()),
        n_run_days=int(win.shape[0]), n_pairs=int(len(rev)),
        forecast_skill=skill,
        revision=dict(corr=float(rev.ours.corr(rev.lseg)), sign_agree_big=float((np.sign(rev.ours[big]) == np.sign(rev.lseg[big])).mean()),
                      slope=float(np.polyfit(rev.lseg, rev.ours, 1)[0]),
                      mean_abs_ours=float(rev.ours.abs().mean()), mean_abs_lseg=float(rev.lseg.abs().mean()),
                      window_corr=float(win.ours.corr(win.lseg)), by_lead=by_lead),
        window_points=[[str(d.date()), round(float(a)), round(float(b))] for d, a, b in win.itertuples()],
    )


# ─── main ─────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--no-backtest", action="store_true")
    a = ap.parse_args()

    era = cached(a.cache, "era5_cities.csv", pull_era5)
    era["ts"] = to_utc_naive(era["ts"])
    act = cached(a.cache, "act_all.csv", lambda: q(
        "SELECT value_date d, demand_mmcf y FROM dna_snbx_weather.lseg.us_gas_demand_actuals WHERE value_date >= '2007-12-01'"))
    y = act.assign(d=pd.to_datetime(act.d)).set_index("d")["y"].astype(float).sort_index()
    pl = cached(a.cache, "platts_total.csv", lambda: q(
        """SELECT flow_date d, demand_volume y FROM dna_snbx_weather.ttg_gold_us.platts_us_demand_dashboard_cache
           WHERE function_type = 'Aggregation' AND demand_sector = 'Total Demand' AND series_type = 'Actual'"""))
    platts = pl.assign(d=pd.to_datetime(pl.d)).set_index("d")["y"].astype(float).sort_index()

    # 2. timing check
    timing = []
    for label, end, hour in [("Stamp = window start, UTC day (as the refresh job reads it)", False, 0.0),
                             ("Stamp = window start, 9am-CT gas day", False, 15.0),
                             ("Stamp = window end, day from 06Z (midnight CT)", True, 6.0),
                             ("Stamp = window end, day from 12Z (chosen)", True, 12.0),
                             ("Stamp = window end, 9am-CT gas day", True, 15.0)]:
        ind_t = city_indices(regrid_windows(era[["lat", "lon", "ts", "t"]], hour, end))
        spec_t = dict(SPEC, ts_is_window_end=end, day_start_hour_utc=hour)
        r = cv(ind_t, y, spec_t)
        mspec = model_spec(ind_t, None, spec_t)
        Xp, yp = xy(ind_t, platts, mspec)
        b0, c = fit(Xp, yp)
        pm = metrics(yp, Xp @ c + b0)
        timing.append(dict(label=label, ts_is_window_end=end, day_start_hour_utc=hour,
                           lseg_cv_winter_mae_d5=r["winter"]["mae_d5"], lseg_cv_winter_corr_d5=r["winter"]["corr_d5"],
                           platts_insample_mae_d5=pm["mae_d5"], platts_insample_r2=pm["r2"]))
        print(timing[-1])

    # 3. CV of the chosen spec
    ind = city_indices(regrid_windows(era[["lat", "lon", "ts", "t"]]))
    perf_cv = cv(ind, y)
    print("CV winter:", {k: round(v, 3) for k, v in perf_cv["winter"].items()})
    print("CV year  :", {k: round(v, 3) for k, v in perf_cv["year"].items()})
    variants = {}
    for name, sp in [("national HDD (one index)", dict(SPEC, heating="us")), ("no hinge", dict(SPEC, hinge_q=None)),
                     ("no lag", dict(SPEC, lags=0)), ("winter-only, no cooling", dict(SPEC, cooling=False))]:
        variants[name] = cv(ind, y, sp)["winter"]
    v1_path = Path(__file__).parent / "ldz_model.json"
    v1 = json.loads(v1_path.read_text())["cv"]["chosen"] if v1_path.exists() else None

    # 4. back-test
    bt = None
    if not a.no_backtest:
        fc = cached(a.cache, "fcst_cities.csv", pull_fcst_archive)
        fc["run_ts"], fc["ts"] = to_utc_naive(fc["run_ts"]), to_utc_naive(fc["ts"])
        ls = cached(a.cache, "lseg_fc.csv", lambda: q(
            """SELECT forecast_date, forecast_run, forecast_time, value_date, demand_mmcf FROM dna_snbx_weather.lseg.us_gas_demand_forecasts
               WHERE forecast_type = 'ecmwf_ens_2wk_avg' AND forecast_date >= '2025-09-25'"""))
        ls["forecast_date"], ls["value_date"] = pd.to_datetime(ls.forecast_date), pd.to_datetime(ls.value_date)
        bt = backtest(era, y, fc, ls)
        print("Back-test revision:", {k: v for k, v in bt["revision"].items() if k != "by_lead"})

    # 5. final fit
    mspec = model_spec(ind, None)
    X, yy = xy(ind, y, mspec)
    b0, coef = fit(X, yy)
    fitted = X @ coef + b0
    spec = dict(
        version=2, fitted_on=pd.Timestamp.today().strftime("%Y-%m-%d"),
        target="LSEG US L48 total gas demand (MMcf/d)", inputs="Meteomatics ERA5 t_mean_2m_24h at ~50 gas-weighted city grid points",
        **mspec, ts_is_window_end=SPEC["ts_is_window_end"], day_start_hour_utc=SPEC["day_start_hour_utc"],
        hinge_q=SPEC["hinge_q"], features=list(X.columns), coef={k: float(v) for k, v in coef.items()}, intercept=b0,
        n_obs=int(len(X)), fit_start=str(X.index.min().date()), fit_end=str(X.index.max().date()),
        in_sample=metrics(yy, fitted),
        perf=dict(cv=perf_cv, variants=variants, v1_reference=v1, timing=timing, backtest=bt),
    )
    MODEL_PATH.write_text(json.dumps(spec, indent=1, default=float), encoding="utf-8")
    print(f"Wrote {MODEL_PATH}")


if __name__ == "__main__":
    main()
