"""Three Gorges reservoir: live level and flows, plus a rain-driven 14-day outlook.

Live data   Changjiang (Yangtze) Water Resources Commission hydrology bureau,
            www.cjh.com.cn — the public real-time table: reservoir level, inflow
            and outflow, and the Cuntan / Wulong gauges at the head of the reservoir.
History     the page only publishes the latest reading, so lpg_desk_refresh.py
            stores one row per day in lpg_desk.three_gorges_levels.
Outlook     a water balance, not a hydrological model:
              inflow  = today's observed inflow x (rain index on day t / rain index today)
              storage += (inflow - assumed outflow) per day
              level   = storage read back through the level-storage curve
            The rain index is catchment rainfall passed through a fast (~7 day) and a
            slow (~60 day) store, so recent rain counts most and the basin drains
            gradually. Outflow is the operator's decision: it is an input here, not a forecast.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from _style import PLOTLY_LAYOUT, INK_PRIMARY, INK_SECONDARY, INK_MUTED, CAT_BLUE, CAT_RED

LIVE_URL = "http://www.cjh.com.cn/sqindex.html"
HISTORY_TABLE = "dna_snbx_weather.lpg_desk.three_gorges_levels"

FLOOD_LIMIT_M = 145.0      # flood-season limit level
NORMAL_POOL_M = 175.0      # normal (full) pool level
TAILWATER_M = 65.0         # typical level below the dam, for the head estimate
MAX_TURBINE_FLOW = 30000   # m3/s through the turbines at full load, approx.
INSTALLED_GW = 22.5

# Published design points of the level-storage curve (m, bn m3): flood limit,
# phase-2 pool, normal pool. A quadratic through them gives a surface area of
# ~1,000 km2 at 175 m against the published 1,084 km2.
_CURVE = np.polyfit([145.0, 156.0, 175.0], [17.15, 23.48, 39.30], 2)

# Indicative operating schedule (month, day, level m): full by end October, drawn
# down through winter and spring, held at the flood limit June to early September.
OPERATING_SCHEDULE = [(1, 1, 173.0), (2, 1, 168.0), (3, 1, 164.0), (4, 1, 160.0), (4, 30, 155.0),
                      (6, 10, 145.0), (9, 10, 146.0), (9, 30, 162.0), (10, 31, 175.0), (12, 31, 173.0)]

FAST_DAYS, SLOW_DAYS, FAST_SHARE = 7.0, 60.0, 0.5
SPINUP_DAYS = 180

_STATIONS = {"三峡水库": "reservoir", "寸滩": "cuntan", "武隆": "wulong", "宜昌": "yichang"}


def storage_bn_m3(level_m):
    return np.polyval(_CURVE, level_m)


def level_from_storage(storage):
    a, b, c = _CURVE
    return (-b + np.sqrt(np.maximum(b * b - 4 * a * (c - np.asarray(storage, dtype=float)), 0))) / (2 * a)


def estimated_output_gw(level_m: float, outflow_m3s: float) -> float:
    """Indicative generation from head x turbined flow (88% overall efficiency)."""
    head = max(level_m - TAILWATER_M, 0)
    return min(9.81 * 0.88 * min(outflow_m3s, MAX_TURBINE_FLOW) * head / 1e6, INSTALLED_GW)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_live_page(html: str) -> dict:
    """Pull the reservoir and its two inflow gauges out of the page's `sssq` array."""
    m = re.search(r"var\s+sssq\s*=\s*(\[.*?\])", html, re.S)
    if not m:
        raise ValueError("real-time table not found on the page")
    out = {}
    for row in json.loads(m.group(1)):
        key = _STATIONS.get(row.get("stnm", "").strip())
        if key:
            out[key] = row
    res = out.get("reservoir")
    if not res or _num(res.get("z")) is None:
        raise ValueError("Three Gorges reservoir row missing from the real-time table")
    beijing = timezone(timedelta(hours=8))
    return {
        "time": datetime.fromtimestamp(int(res["tm"]) / 1000, tz=beijing).replace(tzinfo=None),
        "level_m": _num(res.get("z")),
        "inflow_m3s": _num(res.get("q")),
        "outflow_m3s": _num(res.get("oq")),
        "cuntan_m3s": _num(out.get("cuntan", {}).get("q")),
        "wulong_m3s": _num(out.get("wulong", {}).get("q")),
        "yichang_m3s": _num(out.get("yichang", {}).get("q")),
    }


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_three_gorges_live() -> dict:
    r = requests.get(LIVE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    r.raise_for_status()
    r.encoding = "utf-8"
    return parse_live_page(r.text)


@st.cache_data(ttl=3600, show_spinner=False)
def load_three_gorges_history() -> pd.DataFrame:
    """Daily readings stored by the refresh job; empty until the job has run."""
    from _data import run_query
    cols = ["obs_date", "level_m", "inflow_m3s", "outflow_m3s"]
    try:
        df = run_query(f"SELECT obs_date, level_m, inflow_m3s, outflow_m3s FROM {HISTORY_TABLE} "
                       "WHERE obs_date >= DATE_SUB(CURRENT_DATE(), 365) ORDER BY obs_date")
    except Exception:
        return pd.DataFrame(columns=cols)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["obs_date"] = pd.to_datetime(df["obs_date"])
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _rain_index(precip: np.ndarray) -> np.ndarray:
    """Catchment rain through a fast and a slow store (exponentially weighted means)."""
    fast = slow = float(np.nanmean(precip[:30])) if len(precip) else 0.0
    out = np.empty(len(precip))
    for i, p in enumerate(precip):
        fast += (p - fast) / FAST_DAYS
        slow += (p - slow) / SLOW_DAYS
        out[i] = FAST_SHARE * fast + (1 - FAST_SHARE) * slow
    return out


def recent_balance(history: pd.DataFrame, live: dict, days: int = 7) -> dict:
    """Starting flows for the outlook: {inflow_m3s, outflow_m3s, basis}.

    A single reading is taken at one hour, and outflow follows the daily power
    cycle, so its inflow minus outflow can be far from the daily mean. Once the
    stored history covers the last few days, use the mean inflow of that window
    and the net flow implied by the measured level change (the level is the
    reliable number), which gives an outflow consistent with what the reservoir
    actually did.
    """
    single = {"inflow_m3s": live["inflow_m3s"], "outflow_m3s": live["outflow_m3s"], "basis": "single"}
    if history is None or history.empty:
        return single
    now = pd.Timestamp(live["time"]).normalize()
    h = history[(history["obs_date"] >= now - pd.Timedelta(days=days)) & (history["obs_date"] < now)]
    h = h.dropna(subset=["level_m", "inflow_m3s"])
    if len(h) < 3:
        return single
    span = (now - h["obs_date"].iloc[0]).days
    net = (storage_bn_m3(live["level_m"]) - storage_bn_m3(h["level_m"].iloc[0])) * 1e9 / (span * 86400)
    inflow = float(np.mean(list(h["inflow_m3s"]) + [live["inflow_m3s"]]))
    return {"inflow_m3s": inflow, "outflow_m3s": float(inflow - net), "basis": f"{span}-day"}


def build_outlook(precip_df: pd.DataFrame, live: dict, outflow_m3s: float,
                  inflow_start: float | None = None) -> pd.DataFrame:
    """Daily outlook from the day after the live reading to the end of the rain forecast.

    precip_df: the shared watershed frame (delivery_date, source, precip_mm, precip_clim_mm).
    Returns date, inflow_m3s, inflow_normal_rain_m3s, level_m, level_normal_rain_m3s —
    the `normal_rain` columns are the same balance with climatological rain from today on.
    """
    cols = ["date", "inflow_m3s", "inflow_normal_rain_m3s", "level_m", "level_normal_rain_m"]
    inflow_start = inflow_start or live.get("inflow_m3s")
    if precip_df is None or precip_df.empty or not inflow_start:
        return pd.DataFrame(columns=cols)
    p = precip_df.sort_values("delivery_date").copy()
    p["precip_clim_mm"] = p["precip_clim_mm"].astype(float)
    p["precip_mm"] = p["precip_mm"].astype(float).fillna(p["precip_clim_mm"])
    today = pd.Timestamp(live["time"]).normalize()
    future = p[p["delivery_date"] > today]
    past = p[p["delivery_date"] <= today].tail(SPINUP_DAYS)
    if future.empty or past.empty or p["precip_mm"].isna().all():
        return pd.DataFrame(columns=cols)

    n_past = len(past)
    fcst_rain = np.concatenate([past["precip_mm"].to_numpy(), future["precip_mm"].to_numpy()])
    clim_future = future["precip_clim_mm"].fillna(future["precip_mm"]).to_numpy()
    norm_rain = np.concatenate([past["precip_mm"].to_numpy(), clim_future])
    idx_f, idx_n = _rain_index(np.nan_to_num(fcst_rain)), _rain_index(np.nan_to_num(norm_rain))
    anchor = idx_f[n_past - 1]
    if anchor <= 0:
        return pd.DataFrame(columns=cols)
    inflow_f = inflow_start * idx_f[n_past:] / anchor
    inflow_n = inflow_start * idx_n[n_past:] / anchor

    def _levels(inflow):
        storage = storage_bn_m3(live["level_m"]) + np.cumsum((inflow - outflow_m3s) * 86400 / 1e9)
        return level_from_storage(storage)

    return pd.DataFrame({"date": future["delivery_date"].to_numpy(), "inflow_m3s": inflow_f,
                         "inflow_normal_rain_m3s": inflow_n, "level_m": _levels(inflow_f),
                         "level_normal_rain_m": _levels(inflow_n)})


def operating_schedule(start, end) -> pd.DataFrame:
    """The indicative schedule interpolated to daily values between two dates."""
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize())
    knots_doy = [pd.Timestamp(2001, m, d).dayofyear for m, d, _ in OPERATING_SCHEDULE]
    knots_lvl = [lvl for _, _, lvl in OPERATING_SCHEDULE]
    return pd.DataFrame({"date": days, "level_m": np.interp(np.minimum(days.dayofyear, 365), knots_doy, knots_lvl)})


def _base_layout(fig, title, y_title, height=360):
    fig.update_layout(**PLOTLY_LAYOUT)
    fig.update_layout(title=dict(text=title, font=dict(size=14, color=INK_PRIMARY)), height=height,
                      hovermode="x unified", margin=dict(l=55, r=20, t=50, b=70))
    fig.update_xaxes(hoverformat="%d %b %Y")
    fig.update_yaxes(title_text=y_title)
    return fig


def make_level_chart(history: pd.DataFrame, live: dict, outlook: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    now = pd.Timestamp(live["time"]).normalize()
    hist = history[history["obs_date"] < now] if not history.empty else history
    start = hist["obs_date"].min() if not hist.empty else now - pd.Timedelta(days=14)
    end = outlook["date"].max() if not outlook.empty else now + pd.Timedelta(days=14)
    hover = "%{y:.2f} m<extra>%{fullData.name}</extra>"

    sched = operating_schedule(start, end)
    fig.add_trace(go.Scatter(x=sched["date"], y=sched["level_m"], mode="lines", name="Typical schedule",
                             line=dict(color=INK_MUTED, width=1.5, dash="dot"), hovertemplate=hover))
    if not outlook.empty:
        x0 = pd.concat([pd.Series([now]), outlook["date"]])
        fig.add_trace(go.Scatter(x=x0, y=np.concatenate([[live["level_m"]], outlook["level_normal_rain_m"]]),
                                 mode="lines", name="Outlook if rain were normal",
                                 line=dict(color=INK_SECONDARY, width=1.5, dash="dash"), hovertemplate=hover))
        fig.add_trace(go.Scatter(x=x0, y=np.concatenate([[live["level_m"]], outlook["level_m"]]),
                                 mode="lines", name="Outlook (forecast rain)",
                                 line=dict(color=CAT_BLUE, width=2, dash="dash"), hovertemplate=hover))
    obs_x = pd.to_datetime(list(hist["obs_date"]) + [now])
    obs_y = list(hist["level_m"]) + [live["level_m"]]
    fig.add_trace(go.Scatter(x=obs_x, y=obs_y, mode="lines+markers" if len(obs_x) < 3 else "lines",
                             name="Observed", line=dict(color=CAT_BLUE, width=2.5),
                             marker=dict(size=9, color=CAT_BLUE, line=dict(color="white", width=2)),
                             hovertemplate=hover))
    for lvl, label in ((NORMAL_POOL_M, "Normal pool 175 m"), (FLOOD_LIMIT_M, "Flood limit 145 m")):
        fig.add_hline(y=lvl, line=dict(color=INK_MUTED, width=1), annotation_text=label,
                      annotation_position="top left", annotation_font=dict(size=10, color=INK_MUTED))
    _base_layout(fig, "Reservoir level", "m above sea level")
    values = obs_y + list(sched["level_m"]) + (list(outlook["level_m"]) if not outlook.empty else [])
    fig.update_yaxes(range=[max(FLOOD_LIMIT_M - 3, min(values) - 3), NORMAL_POOL_M + 3])
    return fig


def make_flow_chart(history: pd.DataFrame, live: dict, outlook: pd.DataFrame, outflow_m3s: float,
                    inflow_start: float | None = None) -> go.Figure:
    fig = go.Figure()
    inflow_start = inflow_start or live["inflow_m3s"]
    now = pd.Timestamp(live["time"]).normalize()
    hist = history[history["obs_date"] < now] if not history.empty else history
    hover = "%{y:,.0f} m³/s<extra>%{fullData.name}</extra>"
    out_x = pd.to_datetime(list(hist["obs_date"]) + [now])
    out_y = list(hist["outflow_m3s"]) + [live["outflow_m3s"]]
    fig.add_trace(go.Scatter(x=out_x, y=out_y, mode="lines+markers" if len(out_x) < 3 else "lines",
                             name="Outflow observed", line=dict(color=CAT_RED, width=2),
                             marker=dict(size=9, color=CAT_RED, line=dict(color="white", width=2)),
                             hovertemplate=hover))
    if not outlook.empty:
        x0 = pd.concat([pd.Series([now]), outlook["date"]])
        fig.add_trace(go.Scatter(x=pd.to_datetime([now, outlook["date"].max()]), y=[outflow_m3s, outflow_m3s], mode="lines",
                                 name="Outflow assumed", line=dict(color=CAT_RED, width=1.5, dash="dash"),
                                 hovertemplate=hover))
        fig.add_trace(go.Scatter(x=x0, y=np.concatenate([[inflow_start], outlook["inflow_normal_rain_m3s"]]),
                                 mode="lines", name="Inflow if rain were normal",
                                 line=dict(color=INK_SECONDARY, width=1.5, dash="dash"), hovertemplate=hover))
        fig.add_trace(go.Scatter(x=x0, y=np.concatenate([[inflow_start], outlook["inflow_m3s"]]),
                                 mode="lines", name="Inflow outlook (forecast rain)",
                                 line=dict(color=CAT_BLUE, width=2, dash="dash"), hovertemplate=hover))
    in_x = pd.to_datetime(list(hist["obs_date"]) + [now])
    in_y = list(hist["inflow_m3s"]) + [live["inflow_m3s"]]
    fig.add_trace(go.Scatter(x=in_x, y=in_y, mode="lines+markers" if len(in_x) < 3 else "lines",
                             name="Inflow observed", line=dict(color=CAT_BLUE, width=2.5),
                             marker=dict(size=9, color=CAT_BLUE, line=dict(color="white", width=2)),
                             hovertemplate=hover))
    _base_layout(fig, "Inflow and outflow", "m³/s")
    fig.update_yaxes(rangemode="tozero")
    return fig
