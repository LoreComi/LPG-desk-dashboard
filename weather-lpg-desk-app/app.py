"""Global Weather Dashboard (formerly the LPG Desk Weather Dashboard).

One app for the LPG and coal desks. The sidebar is organised by weather theme,
not by desk; desk-specific definitions are kept where they matter (see below).

  Demand     US HDD by PADD · Asia HDD (Japan, Korea, China) · Regional
             degree days · US Demand Δ (beta, env-gated)
  Hydro      Three Gorges · India · Kalimantan
  Logistics  Panama Canal · Rhine (Kaub) · PADD 3 coastal temps · N. Africa wind
  Hazards    Tropical cyclones
  Maps       Forecast anomaly maps

LPG-desk sections live in this file (+ _data / _charts / _config). Coal-desk
sections live in the coal/ package and keep the coal desk's region definitions
and chart style — China in particular uses the coal split (North/Central/South)
everywhere.

The app opens on an Overview page (one headline tile per topic). The two AI
briefs are pages of their own: LPG and coal use different agents and prompts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from _config import (
    PADD_REGIONS,
    ASIA_REGION_MAP, DEFAULT_ASIA_REGIONS,
    INDIA_SUBREGIONS,
    PADD3_COASTAL_CITIES, DEFAULT_PADD3_CITIES,
    SEASON_LABEL, KALIMANTAN_CATCHMENT,
    FREEZE_THRESHOLD_C,
    NAFRICA_WIND_CORRIDOR, DEFAULT_NAFRICA_PORTS, WIND_GALE_MS,
    HDD_BASE_TEMP, GAS_DEMAND_WEIGHTS, US_WEIGHTED_LABEL, gas_weight_season,
    ENABLE_LDZ_MODEL, RUN_WINDOWS,
    GATUN_ANALOG_YEARS, GATUN_RESTRICTION_FT, GATUN_RATE_SURCHARGE_FT,
    GATUN_FORECAST_METHODS, GATUN_COMPOSITE_YEARS, GATUN_FALLBACK_ANALOG_YEARS,
    GATUN_ENSO_HORIZON_DAYS, GATUN_ENSO_INDEX_BAND, GATUN_ENSO_DECAY_MONTHS,
    PANAMA_PRECIP_LOOKBACK_DAYS, PANAMA_PRECIP_FORECAST_DAYS,
    PANAMA_PRECIP_NEAR_NORMAL_PCT,
    HURRICANE_BASINS,
    is_in_hdd_season, hdd_season_label, hdd_season_start_year,
)
from _data import (
    load_hdd_season, load_hdd_normal_daily, load_hdd_run_comparison, load_hdd_season_history,
    load_asia_hdd_season, load_asia_hdd_normal, load_asia_hdd_season_history, load_asia_hdd_run_comparison,
    compute_season_kpis, build_weighted_us_frames, run_window_totals, run_over_run_change,
    load_india_precip_anomaly,
    load_gatun_lake_levels, build_gatun_analog_overlays, build_gatun_analog_extension,
    build_gatun_composite_forecast, build_gatun_enso_index_forecast,
    load_oni_monthly, oni_to_daily, list_el_nino_onset_years,
    load_panama_precip_anomaly, load_watershed_precip_anomaly, summarize_panama_precip,
    load_padd3_coastal_temps,
    load_hurricane_data,
    load_nafrica_wind,
    load_ldz_v2_inputs,
    prefetch,
)
from _ai_lpg_brief import generate_lpg_brief, brief_to_html_bullets
from _charts import (
    make_hdd_season_chart, make_hdd_run_totals_chart, make_hdd_run_change_chart, make_ldz_change_chart,
    make_asia_hdd_season_chart, make_asia_hdd_bar_chart,
    make_asia_hdd_region_chart, make_asia_hdd_comparison_chart,

    make_india_precip_timeseries, make_india_precip_deviation_chart,
    make_gatun_lake_chart, make_gatun_enso_index_chart, make_gatun_composite_chart,
    make_panama_precip_chart, make_panama_precip_departure_chart,
    make_padd3_temp_chart,
    make_hurricane_map,
    make_wind_corridor_chart, make_wind_exceedance_chart,
)
from _style import CUSTOM_CSS
from coal import views as coal_views
import _three_gorges as tg


st.set_page_config(
    page_title="Global Weather Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ─── KPI / status helpers ────────────────────────────────────────────────────────
def kpi_card(label: str, value, unit: str, delta=None, card_class: str = "") -> str:
    try:
        val_str = f"{float(value):+.1f}" if value is not None and not np.isnan(float(value)) else "N/A"
    except (TypeError, ValueError):
        val_str = "N/A"
    delta_html = ""
    if delta is not None:
        try:
            d = float(delta)
            if not np.isnan(d):
                d_cls = "kpi-delta-up" if d > 0 else ("kpi-delta-down" if d < 0 else "kpi-delta-flat")
                arrow = "▲" if d > 0 else ("▼" if d < 0 else "●")
                delta_html = f'<div class="kpi-delta {d_cls}">{arrow} {abs(d):.1f} vs normal</div>'
        except (TypeError, ValueError):
            pass
    card_class = card_class or ("kpi-card-warm" if val_str.startswith("+") else "kpi-card-cool" if val_str.startswith("-") else "kpi-card-neutral")
    return f'<div class="kpi-card {card_class}"><div class="kpi-label">{label}</div><div class="kpi-value">{val_str} {unit}</div>{delta_html}</div>'


def raw_kpi_card(label: str, value_str: str, card_class: str = "kpi-card-neutral") -> str:
    """KPI card for values that aren't a signed float (status text, counts)."""
    return f'<div class="kpi-card {card_class}"><div class="kpi-label">{label}</div><div class="kpi-value">{value_str}</div></div>'


_STATUS_TAGS = {"critical": "Alert", "warning": "Notice", "good": "OK"}


def status_banner(text: str, level: str = "warning") -> str:
    """Alert banner — bold text tag + label, never color alone (status tokens are reserved)."""
    tag = _STATUS_TAGS.get(level, "Notice")
    return f'<div class="status-banner status-banner-{level}"><span class="status-tag">{tag}</span>{text}</div>'


def forecast_kpi_card(label: str, fcst_hdd, avg_hdd, small: bool = False) -> str:
    """14-day forecast KPI card — styled identically to the season KPI cards."""
    if fcst_hdd is None:
        return raw_kpi_card(label, "N/A", "kpi-card-neutral")
    value_str = f"{fcst_hdd:.0f} HDD"
    if avg_hdd is None:
        return raw_kpi_card(label, value_str, "kpi-card-neutral")
    delta = fcst_hdd - avg_hdd
    card_class = "kpi-card-cool" if delta > 0 else ("kpi-card-warm" if delta < 0 else "kpi-card-neutral")
    d_cls = "kpi-delta-up" if delta > 0 else ("kpi-delta-down" if delta < 0 else "kpi-delta-flat")
    arrow = "\u25b2" if delta > 0 else ("\u25bc" if delta < 0 else "\u25cf")
    word = "colder" if delta > 0 else ("milder" if delta < 0 else "on avg")
    delta_html = f'<div class="kpi-delta {d_cls}">{arrow} {abs(delta):.0f} {word} vs {avg_hdd:.0f} (10-yr avg)</div>'
    size_class = " kpi-card-sm" if small else ""
    return (f'<div class="kpi-card {card_class}{size_class}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value_str}</div>{delta_html}</div>')


def _forecast_vs_10yr(season_df, history_df, group_col, group_value, n_years=10):
    """(forecast_14d_hdd, ten_yr_avg_hdd) for the same day-of-year window."""
    sdf = season_df[season_df[group_col] == group_value] if group_col in season_df.columns else season_df
    fcst = sdf[~sdf["model_label"].str.contains("Actual", na=False)]
    if fcst.empty:
        return None, None
    fcst_total = float(fcst["daily_hdd"].sum())
    fcst_doys = set(pd.to_datetime(fcst["delivery_date"]).dt.dayofyear)
    hdf = history_df[history_df[group_col] == group_value] if group_col in history_df.columns else history_df
    if hdf.empty:
        return fcst_total, None
    years = sorted(hdf["season_start_year"].dropna().unique())[-n_years:]
    yr_totals = []
    for yr in years:
        ydf = hdf[(hdf["season_start_year"] == yr) & (hdf["day_of_year"].isin(fcst_doys))]
        if not ydf.empty:
            yr_totals.append(float(ydf["daily_hdd"].sum()))
    avg = sum(yr_totals) / len(yr_totals) if yr_totals else None
    return fcst_total, avg


def _ordinal(n: int) -> str:
    n = int(n)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def hdd_kpi_card(label: str, kpis: dict | None, small: bool = False) -> str:
    """Season-to-date HDD KPI card — cumulative, vs-normal delta, coldest/warmest rank.

    An HDD delta's sign is the opposite of a raw temperature anomaly: MORE
    HDD than normal means COLDER, so a positive delta gets the cool/blue
    accent here (unlike kpi_card(), built for values where positive == warmer).
    """
    if kpis is None:
        return raw_kpi_card(label, "N/A", "kpi-card-neutral")

    value_str = f"{kpis['cumulative_to_date']:.0f} HDD"
    card_class = "kpi-card-neutral"
    delta_html = ""
    delta = kpis.get("delta_vs_normal")
    if delta is not None and not np.isnan(delta):
        card_class = "kpi-card-cool" if delta > 0 else ("kpi-card-warm" if delta < 0 else "kpi-card-neutral")
        d_cls = "kpi-delta-up" if delta > 0 else ("kpi-delta-down" if delta < 0 else "kpi-delta-flat")
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "●")
        word = "colder" if delta > 0 else ("milder" if delta < 0 else "on normal")
        delta_html = f'<div class="kpi-delta {d_cls}">{arrow} {abs(delta):.0f} HDD {word}</div>'

    rank_html = ""
    rank, pool = kpis.get("rank"), kpis.get("rank_pool_size")
    if rank and pool:
        # rank counts this season plus the `pool` history years (1 = coldest of
        # all of them, up to pool+1 = mildest of all of them). Whichever end
        # it's closer to reads more naturally — e.g. "1st mildest" instead of
        # the technically-equivalent but confusing "(pool+1)th coldest".
        total = pool + 1
        if rank <= total - rank + 1:
            rank_html = f'<div class="kpi-rank">{_ordinal(rank)} coldest of last {pool} yrs</div>'
        else:
            mild_rank = total - rank + 1
            rank_html = f'<div class="kpi-rank">{_ordinal(mild_rank)} mildest of last {pool} yrs</div>'

    size_class = " kpi-card-sm" if small else ""
    return (f'<div class="kpi-card {card_class}{size_class}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value_str}</div>{delta_html}{rank_html}</div>')


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: US HDD BY PADD
# ══════════════════════════════════════════════════════════════════════════════
def _off_season_banner(as_of) -> None:
    """Warn that the numbers below are last winter's final values."""
    if is_in_hdd_season():
        return
    label = hdd_season_label(hdd_season_start_year(as_of)) if as_of is not None else "last winter"
    st.markdown(
        status_banner(f"Not in HDD seasonality — showing final values for {label} below.", "warning"),
        unsafe_allow_html=True,
    )


def render_us_hdd(view: str = "Forecast"):
    """US HDD page. view: 'Forecast' (14-day vs 10-yr avg + run comparison)
    or 'Season so far' (cumulative-to-date vs normal + season charts)."""
    st.markdown(f"#### US HEATING DEGREE DAYS — {view.upper()}")
    st.caption(f"Base {HDD_BASE_TEMP:.0f}°C. Season {SEASON_LABEL}. Source: ERA5 + EC-ens forecast.")

    prefetch(load_hdd_season, load_hdd_normal_daily, load_hdd_run_comparison,
             load_hdd_season_history)   # four independent statements, fetched together
    try:
        season_df = load_hdd_season()
        normal_df = load_hdd_normal_daily()
        run_df = load_hdd_run_comparison()
        history_df = load_hdd_season_history()
    except Exception as e:
        st.error(f"Failed to load US HDD data: {e}")
        return

    # L48 total: always all five PADDs, whatever the PADD picker below shows.
    us = build_weighted_us_frames(season_df, normal_df, history_df, run_df)
    us_kpis = compute_season_kpis(us["season"], us["normal"], us["history"],
                                  "padd_region", US_WEIGHTED_LABEL)
    _off_season_banner(us_kpis["as_of"] if us_kpis else None)

    # Headline L48 box, then the PADDs smaller underneath.
    _, box_col, _ = st.columns([1, 2, 1])
    with box_col:
        if view == "Forecast":
            fhdd, ahdd = _forecast_vs_10yr(us["season"], us["history"], "padd_region", US_WEIGHTED_LABEL)
            card = forecast_kpi_card(f"{US_WEIGHTED_LABEL} · 14-day", fhdd, ahdd)
        else:
            card = hdd_kpi_card(f"{US_WEIGHTED_LABEL} · season so far", us_kpis)
        st.markdown(card, unsafe_allow_html=True)
    # Weight set for the dates this view shows: the forecast window's first day,
    # or the latest actual day for the season-to-date view.
    ref_date = us_kpis["as_of"] if us_kpis else None
    if view == "Forecast":
        fc = us["season"][~us["season"]["model_label"].str.contains("Actual", na=False)]
        if not fc.empty:
            ref_date = fc["delivery_date"].min()
    weight_set = gas_weight_season(pd.Timestamp(ref_date).month) if ref_date is not None else "winter"
    st.caption(
        f"Gas-demand weighted ({weight_set} weights): "
        + ", ".join(f"{p.split(' - ')[0]} {w:.0%}" for p, w in GAS_DEMAND_WEIGHTS[weight_set].items())
    )

    selected_padds = st.multiselect(
        "PADDs", list(PADD_REGIONS.keys()), list(PADD_REGIONS.keys()),
        key="us_hdd_padds", label_visibility="collapsed",
    )
    if not selected_padds:
        st.info("Select at least one PADD.")
    else:
        padd_cols = st.columns(len(selected_padds))
        for i, padd in enumerate(selected_padds):
            with padd_cols[i]:
                if view == "Forecast":
                    fhdd, ahdd = _forecast_vs_10yr(season_df, history_df, "padd_region", padd)
                    card = forecast_kpi_card(padd, fhdd, ahdd, small=True)
                else:
                    kpis = compute_season_kpis(season_df, normal_df, history_df, "padd_region", padd)
                    card = hdd_kpi_card(padd, kpis, small=True)
                st.markdown(card, unsafe_allow_html=True)

    st.divider()

    names = [US_WEIGHTED_LABEL] + selected_padds
    if view == "Forecast":
        if run_df.empty:
            st.info("No model-run data available.")
            return
        st.markdown("##### Run Comparison — 5-day window totals (latest 3 model runs)")
        st.caption(
            "Each box: total HDD per window for each run (darkest = latest), with the run-over-run "
            "change underneath (+ = newer run colder). Only dates covered by all 3 runs are summed, "
            "so runs compare like-for-like."
        )
        cols = st.columns(min(len(names), 3))
        for i, name in enumerate(names):
            totals = run_window_totals(us["run"] if name == US_WEIGHTED_LABEL else run_df, name)
            if totals.empty:
                continue
            with cols[i % len(cols)]:
                with st.container(border=True):
                    st.markdown(f"**{name}**")
                    st.plotly_chart(make_hdd_run_totals_chart(totals, name), use_container_width=True)
                    st.plotly_chart(make_hdd_run_change_chart(run_over_run_change(totals), name),
                                    use_container_width=True)
    else:
        st.markdown("##### Cumulative Season HDD")
        cols = st.columns(min(len(names), 2))
        for i, name in enumerate(names):
            with cols[i % len(cols)]:
                if name == US_WEIGHTED_LABEL:
                    fig = make_hdd_season_chart(us["season"], name, us["normal"], us["history"])
                else:
                    fig = make_hdd_season_chart(season_df, name, normal_df, history_df)
                st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: ASIA HDD
# ══════════════════════════════════════════════════════════════════════════════
def render_asia_hdd(view: str = "Forecast"):
    """Asia HDD page: Japan, South Korea and China North / Central / South, all on
    the coal desk's region definitions, population weights and charts (coal/views.py).

    The LPG-defined Asia HDD tables (asia_hdd_* in lpg_desk) are no longer drawn
    here; they are still built by the refresh job and still feed the LPG AI brief.
    """
    st.markdown(f"#### ASIA HEATING DEGREE DAYS — {view.upper()}")
    coal_views.render_asia_degree_days(view)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: INDIA PRECIPITATION ANOMALY
# ══════════════════════════════════════════════════════════════════════════════
def render_india_precip():
    st.markdown("#### HYDRO — INDIA PRECIPITATION")
    st.caption("Precipitation vs day-of-year climatology by sub-region, actual + 14-day forecast. "
               "Monsoon rainfall sets reservoir inflow and hydro output — and, through it, "
               "thermal coal burn and LPG logistics.")

    try:
        anom_df = load_india_precip_anomaly()
    except Exception as e:
        st.error(f"Failed to load India precipitation data: {e}")
        return

    if anom_df.empty:
        st.info("No India precipitation data available.")
        return

    # KPI cards: show latest actual precip (mm) or deviation % if available
    kpi_cols = st.columns(len(INDIA_SUBREGIONS))
    latest = anom_df[anom_df["precip_actual_mm"].notna()].sort_values("delivery_date").groupby("subregion").last().reset_index()
    for i, (_, row) in enumerate(latest.iterrows()):
        with kpi_cols[i % len(kpi_cols)]:
            dev = row.get("deviation_pct")
            if dev is not None and not np.isnan(dev):
                st.markdown(kpi_card(row["subregion"], dev, "%"), unsafe_allow_html=True)
            else:
                # Show raw precip when no climatology baseline available
                val = row.get("precip_actual_mm", 0)
                st.markdown(raw_kpi_card(row["subregion"], f"{val:.1f} mm/d", "kpi-card-neutral"), unsafe_allow_html=True)

    # Note when deviation is unavailable
    if anom_df["deviation_pct"].isna().all():
        st.markdown(
            status_banner("Anomaly % unavailable — climatology baseline still building (< 1 year of ERA5 history).", "warning"),
            unsafe_allow_html=True,
        )

    st.divider()

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = make_india_precip_timeseries(anom_df)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = make_india_precip_deviation_chart(anom_df)
        st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: PANAMA CANAL
# ══════════════════════════════════════════════════════════════════════════════
def _gatun_status(level_ft: float) -> tuple[str, str]:
    """Draft-restriction status and its KPI card class for a lake level."""
    if level_ft < GATUN_RESTRICTION_FT:
        return "Critical — Major Restrictions", "kpi-card-critical"
    if level_ft < GATUN_RATE_SURCHARGE_FT:
        return "Caution — Rate Surcharges", "kpi-card-warning"
    return "Normal Operations", "kpi-card-good"


def _precip_kpi_card(label: str, window: dict | None) -> str:
    """Accumulated rainfall over a window, with its departure from normal.

    Below-normal rain is the bearish-for-transit case, so it takes the warning
    card; wet gets the neutral 'cool' accent. Departures inside the near-normal
    band are called out as such rather than shown as a small signed number the
    reader would over-read.
    """
    if not window:
        return raw_kpi_card(label, "N/A", "kpi-card-neutral")

    value = f"{window['actual_mm']:.0f} mm"
    pct = window.get("departure_pct")
    if pct is None:
        return raw_kpi_card(label, value, "kpi-card-neutral")

    if abs(pct) < PANAMA_PRECIP_NEAR_NORMAL_PCT:
        card_class, word, arrow, d_cls = "kpi-card-neutral", "near normal", "●", "kpi-delta-flat"
    elif pct < 0:
        card_class, word, arrow, d_cls = "kpi-card-warning", "below normal", "▼", "kpi-delta-down"
    else:
        card_class, word, arrow, d_cls = "kpi-card-cool", "above normal", "▲", "kpi-delta-up"

    delta = f'<div class="kpi-delta {d_cls}">{arrow} {abs(pct):.0f}% {word}</div>'
    return (f'<div class="kpi-card {card_class}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>{delta}</div>')


def _render_gatun_forecast(hist_df: pd.DataFrame, proj_df: pd.DataFrame):
    """Level-forecast block: pick a method, tune its assumptions, draw the curve.

    All three methods extend the *official* ACP forecast rather than replacing
    it — each is anchored on the ACP curve's last level — so they answer "what
    happens after the official horizon runs out", which is the question the
    60-day ACP projection leaves open.
    """
    st.markdown("##### Level forecast")

    # The analog picker is driven by the live ONI record so newly-qualifying
    # events show up on their own; the hardcoded list is only the offline path.
    oni_df, oni_error = pd.DataFrame(), None
    try:
        oni_df = load_oni_monthly()
    except Exception as e:
        oni_error = str(e)

    el_nino_years = list_el_nino_onset_years(oni_df) if not oni_df.empty else {}
    latest_oni = float(oni_df["oni"].iloc[-1]) if not oni_df.empty else 0.0
    available_years = sorted(el_nino_years) or GATUN_FALLBACK_ANALOG_YEARS

    headline = None   # series the threshold verdict below is read off
    ctl, opt = st.columns([1, 2])
    with ctl:
        method = st.radio("Forecast method", GATUN_FORECAST_METHODS,
                          key="gatun_method", horizontal=False)

    if method == "Analog years":
        with opt:
            c1, c2 = st.columns([3, 1])
            with c1:
                years = st.multiselect(
                    "Analog El Nino years",
                    options=available_years,
                    default=[y for y in GATUN_ANALOG_YEARS if y in available_years] or available_years[-3:],
                    format_func=lambda y: (f"{y}  (ONI {el_nino_years[y]:+.2f})"
                                           if y in el_nino_years else str(y)),
                    key="gatun_analog_years",
                    help="Each year is an El Nino onset year — the event that developed "
                         "Sep of that year through the following Jan. Its observed lake "
                         "trajectory is shifted onto today's calendar.",
                )
            with c2:
                extend = st.checkbox("Extend", value=True, key="gatun_extend",
                                     help="Continue each analog past the official forecast's "
                                          "end, applying its level change to the ACP curve's "
                                          "last level.")
        if not years:
            st.info("Pick at least one analog year to draw.")
            return

        overlays = build_gatun_analog_overlays(hist_df, proj_df, years)
        extensions, mean_series = (build_gatun_analog_extension(hist_df, proj_df, years)
                                   if extend else ({}, None))
        missing = [y for y in years if y not in overlays]
        if missing:
            st.caption(f"No ACP level history for {', '.join(str(y) for y in missing)} — skipped.")
        fig = make_gatun_lake_chart(hist_df, proj_df, overlays, extensions, mean_series)
        st.plotly_chart(fig, use_container_width=True)
        headline = mean_series

    elif method == "ENSO index model":
        if oni_df.empty:
            st.error(f"Nino3.4 index unavailable from NOAA CPC — {oni_error}. "
                     "The ENSO index model needs it to fit monthly sensitivities.")
            return
        with opt:
            c1, c2, c3 = st.columns(3)
            with c1:
                target = st.slider("Assumed Nino3.4", -2.5, 3.0, round(latest_oni, 1), 0.1,
                                   key="gatun_enso_target",
                                   help=f"Index held at this level through the coming January, "
                                        f"then decaying to neutral over {GATUN_ENSO_DECAY_MONTHS} "
                                        f"months. Defaults to the latest observed ONI "
                                        f"({latest_oni:+.2f}).")
            with c2:
                band = st.slider("± band", 0.0, 1.5, GATUN_ENSO_INDEX_BAND, 0.1,
                                 key="gatun_enso_band",
                                 help="The model is re-run at target ± this, drawn as a ribbon.")
            with c3:
                horizon = st.slider("Horizon (days)", 90, 730, GATUN_ENSO_HORIZON_DAYS, 30,
                                    key="gatun_enso_horizon")

        nino_daily = oni_to_daily(oni_df)
        central, low, high = build_gatun_enso_index_forecast(
            hist_df, proj_df, nino_daily, target, band, horizon)
        if central is None:
            st.warning("Not enough overlapping lake/index history to fit the ENSO model.")
            return
        fig = make_gatun_enso_index_chart(hist_df, proj_df, central, low, high, target, band)
        st.plotly_chart(fig, use_container_width=True)
        headline = central
        st.caption(
            f"Latest observed ONI: **{latest_oni:+.2f}** ({oni_df['date'].iloc[-1]:%b %Y}, NOAA CPC). "
            "Monthly sensitivities are fit on the full 1965-present record, so the ribbon reflects "
            "the index assumption — not statistical confidence. Nino3.4 historically explains only "
            "a small share of Gatun's month-to-month change; treat the composite below as the "
            "sanity check on this curve."
        )

    else:  # ENSO composite
        with opt:
            c1, c2 = st.columns([3, 1])
            with c1:
                comp_years = st.multiselect(
                    "Composite years",
                    options=available_years,
                    default=[y for y in GATUN_COMPOSITE_YEARS if y in available_years] or available_years[-4:],
                    format_func=lambda y: (f"{y}  (ONI {el_nino_years[y]:+.2f})"
                                           if y in el_nino_years else str(y)),
                    key="gatun_composite_years",
                    help="Averaged rather than regressed — what the lake actually did in "
                         "these events, instead of an extrapolated index slope.",
                )
            with c2:
                horizon = st.slider("Horizon (days)", 90, 730, GATUN_ENSO_HORIZON_DAYS, 30,
                                    key="gatun_comp_horizon")
        if not comp_years:
            st.info("Pick at least one year to composite.")
            return

        extensions, mean_series, std_series = build_gatun_composite_forecast(
            hist_df, proj_df, comp_years, horizon)
        if not extensions:
            st.warning("No ACP level history for the selected composite years.")
            return
        fig = make_gatun_composite_chart(hist_df, proj_df, extensions, mean_series, std_series)
        st.plotly_chart(fig, use_container_width=True)
        headline = mean_series

    # Whichever method is showing, say plainly whether it breaches a threshold.
    _render_forecast_verdict(headline)


def _render_forecast_verdict(series):
    """Flag the deepest point of whichever projection is on screen against the
    two draft thresholds, so the chart's trading implication is stated in words."""
    if series is None or len(series) == 0:
        return
    trough = float(series.min())
    trough_date = series.idxmin()
    if trough < GATUN_RESTRICTION_FT:
        level, msg = "critical", (f"Projection troughs at {trough:.1f} ft around "
                                  f"{pd.Timestamp(trough_date):%b %Y} — below the "
                                  f"{GATUN_RESTRICTION_FT:.0f} ft restriction line. VLGCs would "
                                  "face draft limits or a Cape reroute.")
    elif trough < GATUN_RATE_SURCHARGE_FT:
        level, msg = "warning", (f"Projection troughs at {trough:.1f} ft around "
                                 f"{pd.Timestamp(trough_date):%b %Y} — below the "
                                 f"{GATUN_RATE_SURCHARGE_FT:.0f} ft surcharge line, above the "
                                 "restriction line.")
    else:
        level, msg = "good", (f"Projection stays above {GATUN_RATE_SURCHARGE_FT:.0f} ft "
                              f"throughout (trough {trough:.1f} ft) — no transit constraint implied.")
    st.markdown(status_banner(msg, level), unsafe_allow_html=True)


def _render_watershed_block(load_fn, label: str, heading: str, caption: str, table_hint: str = ""):
    """Catchment rainfall vs normal: KPI row, forecast verdict, daily + cumulative charts.

    Shared by the Panama Canal page and every Hydro page. `load_fn` returns the
    watershed frame (delivery_date, source, precip_mm, precip_clim_mm,
    precip_clim_std_mm); `table_hint` names the sandbox table to (re)build when
    the load fails.
    """
    st.markdown(f"##### {heading}")
    st.caption(caption)

    try:
        precip_df = load_fn()
    except Exception as e:
        hint = (f" If {table_hint} has not been built yet, run lpg_desk_refresh.py in "
                "Databricks to populate it.") if table_hint else ""
        st.markdown(status_banner(f"{label} precipitation unavailable.{hint} ({e})", "warning"),
                    unsafe_allow_html=True)
        return

    if precip_df.empty:
        st.info(f"No {label} precipitation data available.")
        return

    summary = summarize_panama_precip(precip_df)
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(_precip_kpi_card(f"Last {PANAMA_PRECIP_LOOKBACK_DAYS}d rainfall",
                                     summary["lookback"]), unsafe_allow_html=True)
    with k2:
        st.markdown(_precip_kpi_card(f"Next {PANAMA_PRECIP_FORECAST_DAYS}d forecast",
                                     summary["forecast"]), unsafe_allow_html=True)
    with k3:
        cum = summary["cumulative_departure_mm"]
        if cum is None:
            st.markdown(raw_kpi_card("Cumulative vs normal", "N/A"), unsafe_allow_html=True)
        else:
            cls = "kpi-card-warning" if cum < 0 else "kpi-card-cool"
            st.markdown(raw_kpi_card("Cumulative vs normal", f"{cum:+.0f} mm", cls),
                        unsafe_allow_html=True)

    fcst = summary.get("forecast")
    if fcst and fcst.get("departure_pct") is not None:
        pct, mm = fcst["departure_pct"], fcst["departure_mm"]
        if abs(pct) < PANAMA_PRECIP_NEAR_NORMAL_PCT:
            level, verdict = "good", f"near normal ({pct:+.0f}%)"
        elif pct < 0:
            level, verdict = "warning", f"BELOW normal ({pct:+.0f}%, {mm:+.0f} mm)"
        else:
            level, verdict = "good", f"ABOVE normal ({pct:+.0f}%, {mm:+.0f} mm)"
        st.markdown(
            status_banner(f"Next {fcst['days']} days of catchment rainfall are forecast "
                          f"{verdict} — {fcst['actual_mm']:.0f} mm vs a "
                          f"{fcst['normal_mm']:.0f} mm normal.", level),
            unsafe_allow_html=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(make_panama_precip_chart(precip_df, label), use_container_width=True)
    with c2:
        st.plotly_chart(make_panama_precip_departure_chart(precip_df, label), use_container_width=True)


def _render_panama_precip():
    """Watershed rainfall vs normal — the upstream driver of the level charts above."""
    _render_watershed_block(
        load_panama_precip_anomaly, "Canal Watershed", "Watershed precipitation vs normal",
        "Area-average rainfall over the Gatun / Alhajuela catchment against its day-of-year "
        "normal. Rain into this catchment is the lake's only inflow, so a sustained dry "
        "departure leads the level down by weeks to months.",
        table_hint="panama_precip_anomaly",
    )


# ══════════════════════════════════════════════════════════════════════════════
# HYDRO: THREE GORGES · KALIMANTAN  (India = render_india_precip above)
# ══════════════════════════════════════════════════════════════════════════════
def _render_three_gorges_reservoir():
    """Live reservoir level and flows, with the rain-driven 14-day outlook."""
    st.markdown("##### Reservoir level and flows")
    try:
        live = tg.fetch_three_gorges_live()
    except Exception as e:
        st.markdown(status_banner(f"Live reservoir data unavailable from the Yangtze hydrology "
                                  f"bureau (cjh.com.cn). ({e})", "warning"), unsafe_allow_html=True)
        return
    level, inflow, outflow = live["level_m"], live["inflow_m3s"], live["outflow_m3s"]
    st.caption(f"Reading of {live['time']:%d %b %Y %H:%M} Beijing time · Yangtze hydrology bureau "
               "(Changjiang Water Resources Commission).")

    cards = [raw_kpi_card("Level", f"{level:.2f} m"),
             raw_kpi_card("Below full pool (175 m)", f"{tg.NORMAL_POOL_M - level:.2f} m")]
    if inflow is not None and outflow is not None:
        net = inflow - outflow
        cards += [raw_kpi_card("Inflow", f"{inflow:,.0f} m³/s"),
                  raw_kpi_card("Outflow", f"{outflow:,.0f} m³/s"),
                  raw_kpi_card("Net (in − out)", f"{net:+,.0f} m³/s",
                               "kpi-card-cool" if net >= 0 else "kpi-card-warning"),
                  raw_kpi_card("Est. output", f"{tg.estimated_output_gw(level, outflow):.1f} GW")]
    for col, card in zip(st.columns(len(cards)), cards):
        col.markdown(card, unsafe_allow_html=True)
    if inflow is None or outflow is None:
        st.info("The bureau has not published inflow / outflow with this reading, so no outlook can be drawn.")
        return

    history = tg.load_three_gorges_history()
    try:
        precip_df = coal_views.load_three_gorges_precip_frame()
    except Exception:
        precip_df = pd.DataFrame()
    step = 100
    start = tg.recent_balance(history, live)
    basis = ("default = this reading's outflow" if start["basis"] == "single"
             else f"default = {start['basis']} average implied by the level change")
    assumed = st.slider(f"Assumed outflow over the outlook (m³/s) — the operator's decision, {basis}",
                        min_value=4000, max_value=45000, step=step,
                        value=int(min(max(round(start["outflow_m3s"] / step) * step, 4000), 45000)),
                        key="tg_outflow")
    outlook = tg.build_outlook(precip_df, live, float(assumed), start["inflow_m3s"])

    if not outlook.empty:
        end, days = outlook.iloc[-1], len(outlook)
        chg = end["level_m"] - level
        vs_normal = end["level_m"] - end["level_normal_rain_m"]
        st.markdown(status_banner(
            f"At {assumed:,} m³/s outflow the level reaches about {end['level_m']:.1f} m in {days} days "
            f"({chg:+.1f} m), with inflow moving from {start['inflow_m3s']:,.0f} to about {end['inflow_m3s']:,.0f} m³/s. "
            f"That is {vs_normal:+.2f} m against the same balance with normal rain.",
            "good" if vs_normal >= 0 else "warning"), unsafe_allow_html=True)
    else:
        st.info("No catchment rain forecast available, so only the live reading is shown.")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(tg.make_level_chart(history, live, outlook), use_container_width=True)
    with c2:
        st.plotly_chart(tg.make_flow_chart(history, live, outlook, float(assumed), start["inflow_m3s"]), use_container_width=True)
    if start["basis"] == "single":
        st.caption("Fewer than three stored daily readings: the outlook starts from this single reading. "
                   "It is taken at one hour and outflow follows the daily power cycle, so the drawdown "
                   "can be overstated. History builds up one point per day once lpg_desk_refresh.py "
                   "has run (table three_gorges_levels); the outlook then starts from the 7-day balance.")
    with st.expander("How the outlook is built, and how far to trust it"):
        gauges = [f"{name} {v:,.0f} m³/s" for name, v in (("Cuntan (Yangtze)", live.get("cuntan_m3s")),
                                                           ("Wulong (Wu river)", live.get("wulong_m3s"))) if v]
        st.markdown(
            "- **Inflow** starts at today's observed inflow and moves in proportion to a rain index: "
            "catchment rainfall (ERA5 actuals, then the 14-day ECMWF-ENS mean) passed through a fast "
            "(~7 day) and a slow (~60 day) store. It is anchored on today's reading, not calibrated on "
            "past inflows, because no inflow history is stored yet.\n"
            "- **Level** is a water balance: storage changes by inflow minus the assumed outflow, and is "
            "read back through the published level-storage curve (17.15 bn m³ at 145 m, 39.3 bn m³ at 175 m).\n"
            "- **Checked** against October 2026 readings using the observed flows: the balance alone "
            "drifted about 0.5 m over 14 days. Inflow-forecast error comes on top of that and has not "
            "been measured.\n"
            "- **Not modelled**: releases from the upstream cascade (Xiangjiaba, Xiluodu, Baihetan, "
            "Wudongde), which set most of the dry-season inflow, and the operator's outflow decisions. "
            "The estimated output is head × outflow, indicative only.\n"
            + (f"- **Upstream gauges now**: {', '.join(gauges)}. Their sum arrives at the dam within "
               "about two days, so it is the best short-range check on the inflow line." if gauges else ""))


def render_three_gorges():
    st.markdown("#### HYDRO — THREE GORGES / UPPER YANGTZE")
    st.caption("Rainfall over the catchment upstream of the Three Gorges Dam (~1M km²). Wet = more "
               "Chinese hydro output and less thermal coal burn; dry = the reverse. "
               "Source: ERA5 + ECMWF-ENS via the coal sandbox.")
    _render_three_gorges_reservoir()
    st.divider()
    _render_watershed_block(
        coal_views.load_three_gorges_precip_frame, "Three Gorges", "Catchment precipitation vs normal",
        "Area-average daily precipitation since 1 January against the day-of-year climatology, "
        "with the 14-day ECMWF-ENS forecast.",
    )
    st.divider()
    if st.toggle("Show 15-day precipitation-deviation maps (catchment outlined)", key="tg_maps"):
        coal_views.render_three_gorges_maps()


def render_kalimantan():
    st.markdown("#### HYDRO — KALIMANTAN")
    box = KALIMANTAN_CATCHMENT
    st.caption("Rainfall over the interior river basins of Indonesian Borneo (Kayan, Mahakam, Barito, "
               "Kapuas): hydro inflow, and the river levels coal barging depends on. "
               f"Box {box['lat_min']:+.1f}° to {box['lat_max']:+.1f}° lat, "
               f"{box['lon_min']:.1f}° to {box['lon_max']:.1f}° E.")
    _render_watershed_block(
        lambda: load_watershed_precip_anomaly("kalimantan_precip_anomaly"),
        "Kalimantan", "Basin precipitation vs normal",
        "Area-average daily precipitation against its day-of-year normal (ERA5 actuals + "
        "14-day ECMWF-ENS forecast).",
        table_hint="kalimantan_precip_anomaly",
    )


def render_gatun_lake():
    st.markdown("#### PANAMA CANAL — GATUN LAKE")
    st.caption("Observed water level and official ACP forecast, extended by El Nino analogs or "
               "an ENSO-index model, plus the watershed rainfall driving them. "
               "Sources: Panama Canal Authority + NOAA CPC (live), ECMWF via Databricks.")

    try:
        hist_df, proj_df = load_gatun_lake_levels()
    except Exception as e:
        st.error(f"Gatun Lake data unavailable: {e}")
        return

    if hist_df.empty:
        st.warning("No Gatun Lake level data — the ACP endpoint may be unreachable.")
        return

    recent = hist_df.sort_values("date")
    current_level = float(recent["level_ft"].iloc[-1])
    status, card_class = _gatun_status(current_level)

    trend = ""
    week_ago = recent[recent["date"] <= recent["date"].iloc[-1] - pd.Timedelta(days=7)]
    if not week_ago.empty:
        delta = current_level - float(week_ago["level_ft"].iloc[-1])
        trend = f"{'▲' if delta > 0 else '▼'} {abs(delta):.2f} ft over 7 days"

    kc1, kc2, kc3 = st.columns([1, 1, 2])
    with kc1:
        st.markdown(raw_kpi_card("Gatun Lake Level", f"{current_level:.1f} ft", card_class),
                    unsafe_allow_html=True)
    with kc2:
        st.markdown(raw_kpi_card("7-day trend", trend or "N/A", "kpi-card-neutral"),
                    unsafe_allow_html=True)
    with kc3:
        st.markdown(raw_kpi_card("Status", status, card_class), unsafe_allow_html=True)

    st.divider()
    _render_gatun_forecast(hist_df, proj_df)
    st.divider()
    _render_panama_precip()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5: PADD 3 COASTAL
# ══════════════════════════════════════════════════════════════════════════════
def render_padd3_coastal():
    st.markdown("#### PADD 3 COASTAL TEMPERATURES")
    st.caption("Key LPG export terminals. Freeze events impact loading operations and vessel scheduling.")

    try:
        temp_df = load_padd3_coastal_temps()
    except Exception as e:
        st.error(f"Failed to load PADD 3 coastal data: {e}")
        return

    if temp_df.empty:
        st.info("No PADD 3 coastal temperature data available.")
        return

    fcst = temp_df[temp_df["source"] == "forecast"]
    freeze_days = fcst[fcst["temperature_c"] <= FREEZE_THRESHOLD_C]
    if not freeze_days.empty:
        cities_at_risk = freeze_days["city"].unique().tolist()
        st.markdown(
            status_banner(f"{len(cities_at_risk)} terminal(s) forecast below "
                          f"{FREEZE_THRESHOLD_C:.0f}°C: {', '.join(cities_at_risk)}", "critical"),
            unsafe_allow_html=True,
        )

    selected_cities = st.multiselect(
        "Terminals", list(PADD3_COASTAL_CITIES.keys()), DEFAULT_PADD3_CITIES,
        key="padd3_cities", label_visibility="collapsed",
    )
    if not selected_cities:
        st.info("Select at least one terminal.")
        return

    st.divider()

    fig = make_padd3_temp_chart(temp_df, selected_cities)
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6: HURRICANES
# ══════════════════════════════════════════════════════════════════════════════
HURRICANE_VIEWS = ["Global", "US Gulf & NW Australia"]


def render_hurricanes(view: str = "Global"):
    """Tropical cyclones. 'Global' = every basin (NHC + JTWC + IBTrACS, coal loader);
    'US Gulf & NW Australia' = the two LPG export basins with observed tracks."""
    if view == "Global":
        st.markdown("#### TROPICAL CYCLONES — GLOBAL")
        coal_views.render_global_hurricanes()
        return
    st.markdown("#### TROPICAL CYCLONES — US GULF/ATLANTIC & NW AUSTRALIA")
    st.caption(
        "Live active-storm tracking (NHC + IBTrACS). LPG export/loading disruption risk. "
        "Solid line = observed track so far, dotted line = forecast."
    )

    with st.spinner("Fetching live storm data…"):
        try:
            storms, sources = load_hurricane_data()
        except Exception as e:
            st.error(f"Hurricane data unavailable: {e}")
            return

    src_caption = "  ·  ".join(f"**{k}**: {v}" for k, v in sources.items())
    st.caption(f"Sources — {src_caption}")

    map_cols = st.columns(2)
    for col, (region_name, bbox) in zip(map_cols, HURRICANE_BASINS.items()):
        with col:
            fig = make_hurricane_map(storms, region_name, bbox)
            st.plotly_chart(fig, use_container_width=True)

    if not storms:
        st.markdown(status_banner("No active tropical cyclones in the US Gulf/Atlantic or "
                                   "NW Australia region at this time.", "good"), unsafe_allow_html=True)
        return

    max_wind = max(s["wind_kt"] for s in storms)
    if max_wind >= 64:
        st.markdown(status_banner(f"{len(storms)} active storm(s) tracked — strongest at "
                                   f"{max_wind} kt.", "critical"), unsafe_allow_html=True)
    else:
        st.markdown(status_banner(f"{len(storms)} active storm(s) tracked — strongest at "
                                   f"{max_wind} kt.", "warning"), unsafe_allow_html=True)

    st.divider()
    st.markdown("##### ACTIVE STORMS")
    rows = [{
        "Name": s["name"], "Region": s["basin"], "Category": s["category"],
        "Wind (kt)": s["wind_kt"], "Pressure (mb)": s.get("pressure_mb", "N/A"),
        "Lat": f"{s['lat']:.1f}°{'N' if s['lat'] >= 0 else 'S'}",
        "Lon": f"{abs(s['lon']):.1f}°{'E' if s['lon'] >= 0 else 'W'}",
        "Last update": s.get("last_update", "N/A"),
    } for s in storms]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 7: NORTH AFRICA WIND
# ══════════════════════════════════════════════════════════════════════════════
def render_nafrica_wind():
    st.markdown("#### NORTH AFRICA — HIGH WIND SPEEDS")
    st.caption("Tangier → Algeria → Port Said shipping corridor. "
               "Sustained high winds disrupt LPG loading and tanker scheduling.")

    try:
        wind_df = load_nafrica_wind()
    except Exception as e:
        st.error(f"Failed to load North Africa wind data: {e}")
        return

    if wind_df.empty:
        st.info("No wind data available.")
        return

    fcst = wind_df[wind_df["source"] == "forecast"]
    # Flag if ≥10% of ensemble members (5/50) forecast gale-force winds
    gale_events = fcst[fcst["pct_above_gale"] >= 10.0]
    if not gale_events.empty:
        cities_gale = gale_events["city"].unique().tolist()
        max_pct = int(gale_events.groupby("city")["pct_above_gale"].max().max())
        st.markdown(
            status_banner(f"{', '.join(cities_gale)} — up to {max_pct}% of members "
                          f"forecast ≥{WIND_GALE_MS:.0f} m/s in the next 14 days", "critical"),
            unsafe_allow_html=True,
        )

    selected_cities = st.multiselect(
        "Ports", list(NAFRICA_WIND_CORRIDOR.keys()), DEFAULT_NAFRICA_PORTS,
        key="nafrica_cities", label_visibility="collapsed",
    )
    if not selected_cities:
        st.info("Select at least one port.")
        return

    st.divider()

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = make_wind_corridor_chart(wind_df, selected_cities)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = make_wind_exceedance_chart(wind_df)
        st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 0: AI LPG MARKET BRIEF
# ══════════════════════════════════════════════════════════════════════════════

_BRIEF_CSS = """
<style>
.brief-box {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 20px 24px;
    margin: 12px 0;
}
.brief-bullet {
    padding: 8px 0;
    border-bottom: 1px solid var(--border);
    font-size: 0.92rem;
    line-height: 1.5;
    color: var(--text-primary);
}
.brief-bullet:last-child { border-bottom: none; }
.brief-bullet b { color: var(--accent); }
.signal-card {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 16px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
.signal-bullish { background: #e9f7e9; color: #0f5c0f; border: 1px solid rgba(12,163,12,0.30); }
.signal-bearish { background: #fbeaea; color: #7a1f1f; border: 1px solid rgba(194,47,47,0.30); }
.signal-neutral { background: rgba(20,20,15,0.05); color: var(--text-secondary); border: 1px solid var(--border); }
</style>
"""


def _get_az_credentials() -> tuple:
    """Retrieve Azure OpenAI credentials — same pattern as Coal Desk app."""
    import os

    # 1. Try environment variables (app.yaml valueFrom)
    tenant = os.environ.get("AZURE_TENANT_ID", "")
    client = os.environ.get("AZURE_CLIENT_ID", "")
    secret = os.environ.get("AZURE_CLIENT_SECRET", "")
    if all([tenant, client, secret]):
        return tenant, client, secret

    # 2. Databricks SDK dbutils (works in Apps runtime context)
    try:
        from databricks.sdk.runtime import dbutils as sdk_dbutils
        tenant = sdk_dbutils.secrets.get("commodity-news-secrets", "azure-tenant-id")
        client = sdk_dbutils.secrets.get("commodity-news-secrets", "azure-client-id")
        secret = sdk_dbutils.secrets.get("commodity-news-secrets", "azure-client-secret")
        if all([tenant, client, secret]):
            return tenant, client, secret
    except Exception:
        pass

    # 3. WorkspaceClient secrets API
    try:
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        tenant = w.dbutils.secrets.get(scope="commodity-news-secrets", key="azure-tenant-id")
        client = w.dbutils.secrets.get(scope="commodity-news-secrets", key="azure-client-id")
        secret = w.dbutils.secrets.get(scope="commodity-news-secrets", key="azure-client-secret")
        if all([tenant, client, secret]):
            return tenant, client, secret
    except Exception:
        pass

    return "", "", ""


def _render_signal_pill(label: str, signal: str) -> str:
    cls = f"signal-{signal.lower()}"
    arrow = "▲" if signal == "BULLISH" else ("▼" if signal == "BEARISH" else "●")
    return f'<span class="signal-card {cls}">{arrow} {label}: {signal}</span>'


def render_lpg_brief(auto_generate: bool = False):
    """AI LPG market brief. `auto_generate=True` runs the analysis immediately
    (used when this page is reached via the sidebar's "Generate AI Brief"
    button, so that one click both navigates here and starts the run —
    no separate in-page Generate click needed for the first run)."""
    st.markdown("#### AI LPG MARKET BRIEF")
    st.caption(
        "6-agent AI analysis: storm supply risk · US propane demand · "
        "Asia LPG demand · India monsoon logistics · Panama Canal transit → LPG market outlook"
    )
    st.markdown(_BRIEF_CSS, unsafe_allow_html=True)

    tenant_id, client_id, client_secret = _get_az_credentials()
    if not all([tenant_id, client_id, client_secret]):
        st.warning(
            "Azure OpenAI credentials not found. "
            "Configure `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET` "
            "in environment variables or Databricks secrets (scope: **commodity-news-secrets**)."
        )
        return

    cached = st.session_state.get("lpg_brief_result")
    regenerate = False
    if cached:
        col_txt, col_btn = st.columns([5, 1])
        with col_btn:
            regenerate = st.button("Regenerate", key="lpg_brief_btn")

    generate = auto_generate or regenerate

    if not generate and not cached:
        generate = st.button("Generate AI Brief", type="primary", key="lpg_brief_btn_inline")
        if not generate:
            st.caption("Runs 6 Azure OpenAI calls (~20-30 seconds).")
            with st.expander("What each agent analyses"):
                st.markdown("""
| Agent | Data source | Market signal |
|---|---|---|
| Hurricane | NHC + JTWC live storms | PADD 3 terminal disruption → Mont Belvieu |
| US HDD | ERA5 + EC-ens by PADD | Propane heating demand → stock draws |
| Asia HDD | Population-weighted Japan/Korea/China | NE Asia LPG imports → FEI |
| India Monsoon | ERA5 + EC-ens precipitation | Port congestion → India CFR premium |
| Panama Canal | Gatun Lake live level | VLGC transit constraints → freight/ARB |
| Synthesis | All 5 agents combined | Net LPG market direction |
""")
            return

    if generate:
        progress = st.empty()

        def _prog(msg: str):
            progress.caption(msg)

        try:
            _prog("Loading storm data…")
            storms_result = load_hurricane_data()
            storms, _ = storms_result if isinstance(storms_result, tuple) else (storms_result, {})

            _prog("Computing US HDD KPIs…")
            padd_kpis = {}
            try:
                season_df = load_hdd_season()
                normal_df = load_hdd_normal_daily()
                history_df = load_hdd_season_history()
                for padd in PADD_REGIONS:
                    padd_kpis[padd] = compute_season_kpis(
                        season_df, normal_df, history_df, "padd_region", padd)
            except Exception:
                pass

            _prog("Computing Asia HDD KPIs…")
            asia_kpis = {}
            try:
                asia_season = load_asia_hdd_season()
                asia_normal = load_asia_hdd_normal()
                asia_history = load_asia_hdd_season_history()
                for region in ASIA_REGION_MAP:
                    asia_kpis[region] = compute_season_kpis(
                        asia_season, asia_normal, asia_history, "region", region)
            except Exception:
                pass

            _prog("Loading India precipitation…")
            india_summary = {}
            try:
                anom_df = load_india_precip_anomaly()
                if not anom_df.empty:
                    actuals = anom_df[anom_df["precip_actual_mm"].notna()]
                    for sub in actuals["subregion"].unique():
                        sdf = actuals[actuals["subregion"] == sub]
                        india_summary[sub] = {
                            "avg_actual_mm": float(sdf["precip_actual_mm"].mean()),
                            "avg_clim_mm": float(sdf["precip_clim_mm"].mean()) if sdf["precip_clim_mm"].notna().any() else None,
                            "avg_deviation_pct": float(sdf["deviation_pct"].mean()) if sdf["deviation_pct"].notna().any() else None,
                        }
            except Exception:
                pass

            _prog("Loading Gatun Lake level…")
            gatun_level = None
            gatun_trend = ""
            try:
                hist_df, _ = load_gatun_lake_levels()
                if not hist_df.empty:
                    recent = hist_df.sort_values("date").tail(14)
                    gatun_level = float(recent["level_ft"].iloc[-1])
                    if len(recent) >= 7:
                        week_ago = float(recent["level_ft"].iloc[-7])
                        delta = gatun_level - week_ago
                        gatun_trend = f"{'rising' if delta > 0 else 'falling'} {abs(delta):.1f} ft over last 7 days"
            except Exception:
                pass

            result = generate_lpg_brief(
                storms=storms,
                padd_kpis=padd_kpis,
                asia_kpis=asia_kpis,
                india_precip_summary=india_summary,
                gatun_level_ft=gatun_level,
                gatun_trend=gatun_trend,
                azure_tenant_id=tenant_id,
                azure_client_id=client_id,
                azure_client_secret=client_secret,
                progress_cb=_prog,
            )
            st.session_state["lpg_brief_result"] = result
            cached = result

        except Exception as exc:
            progress.empty()
            st.error(f"Brief generation failed: {exc}")
            import traceback
            with st.expander("Error details"):
                st.code(traceback.format_exc())
            return

        progress.empty()

    if not cached:
        return

    # Agent signal pills
    signals = cached.get("signals", {})
    pills = " &nbsp; ".join([
        _render_signal_pill("Storms", signals.get("hurricane", "NEUTRAL")),
        _render_signal_pill("US HDD", signals.get("us_hdd", "NEUTRAL")),
        _render_signal_pill("Asia HDD", signals.get("asia_hdd", "NEUTRAL")),
        _render_signal_pill("India", signals.get("india_precip", "NEUTRAL")),
        _render_signal_pill("Panama", signals.get("panama_canal", "NEUTRAL")),
    ])
    overall = signals.get("synthesis", "NEUTRAL")
    overall_pill = _render_signal_pill("NET", overall)
    st.markdown(f"{pills} &nbsp;&nbsp; {overall_pill}", unsafe_allow_html=True)

    st.markdown("---")

    # Synthesis brief
    gatun_str = (f" · Gatun {cached['gatun_level_ft']:.1f} ft"
                 if cached.get("gatun_level_ft") else "")
    st.markdown(f"**LPG Market Brief**{gatun_str} · {cached['generated_at']}")
    st.markdown(
        f'<div class="brief-box">{brief_to_html_bullets(cached["synthesis"])}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("##### SPECIALIST AGENT OUTPUTS")
    c1, c2 = st.columns(2)
    with c1:
        with st.expander("Hurricane / terminal supply risk"):
            st.markdown(cached["hurricane"])
        with st.expander("US HDD / propane heating demand"):
            st.markdown(cached["us_hdd"])
        with st.expander("India monsoon / LPG logistics"):
            st.markdown(cached["india_precip"])
    with c2:
        with st.expander("Asia HDD / LPG import demand"):
            st.markdown(cached["asia_hdd"])
        gatun_exp = (f"Panama Canal — {cached['gatun_level_ft']:.1f} ft"
                     if cached.get("gatun_level_ft") else "Panama Canal")
        with st.expander(gatun_exp):
            st.markdown(cached["panama_canal"])


# ══════════════════════════════════════════════════════════════════════════════
# US GAS-DEMAND CHANGE MODEL  (BETA — only registered when ENABLE_LDZ_MODEL is set)
# ══════════════════════════════════════════════════════════════════════════════
_LDZ_SERIES_COLORS = {
    "US L48": "#1c1e21", "Northeast": "#1f6feb", "Midwest": "#d9480f",
    "South": "#2b8a3e", "West": "#7048e8", "Power burn (CDD)": "#c2255c",
}


def _ldz_change_section(change: pd.DataFrame, names: list[str], split_note: str) -> None:
    """Headline totals + one bar chart per series (shared by v1 and v2)."""
    total = change[(change["series"] == "US L48") & (change["window"] == "Total")]
    cols = st.columns(max(len(total), 1))
    for c, (_, r) in zip(cols, total.iterrows()):
        c.metric(f"L48 · {r['pair']} · {int(r['n_days'])} days", f"{r['change_mmcfd']:+,.0f} MMcf/d",
                 help="Mean daily change in modelled demand over all forecast days both runs cover.")
    st.divider()
    st.markdown("##### Run-over-run change by window (mean MMcf/d per day)")
    st.caption(split_note)
    grid = st.columns(3)
    for i, name in enumerate(n for n in names if n in change["series"].unique()):
        with grid[i % 3]:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.plotly_chart(make_ldz_change_chart(change[change["series"] == name], name,
                                                      _LDZ_SERIES_COLORS.get(name)),
                                use_container_width=True)


def _ldz_performance(spec: dict) -> None:
    """Validation numbers stored in ldz_model_v2.json by fit_ldz_v2.py."""
    perf = spec.get("perf") or {}
    cv, v1, bt = perf.get("cv", {}), perf.get("v1_reference"), perf.get("backtest")
    if not cv:
        return
    with st.expander("Model performance (out-of-sample)", expanded=False):
        w, y = cv["winter"], cv["year"]
        rows = [("5-day change error (MMcf/d)", "mae_d5", "{:,.0f}"), ("1-day change error (MMcf/d)", "mae_d1", "{:,.0f}"),
                ("Correlation of 5-day changes", "corr_d5", "{:.3f}"), ("Level error (MMcf/d)", "level_mae", "{:,.0f}"),
                ("Level error (%)", "mape", "{:.1f}%"), ("R² (level)", "r2", "{:.3f}")]
        tbl = pd.DataFrame({
            "Metric": [r[0] for r in rows],
            "v1 (PADD boxes), winter": [r[2].format(v1[r[1]]) if v1 and r[1] in v1 else "–" for r in rows],
            "v2, winter": [r[2].format(w[r[1]]) for r in rows],
            "v2, full year": [r[2].format(y[r[1]]) for r in rows],
        })
        st.markdown("**Cross-validation** — each winter 2019-20…2025-26 predicted by a model trained only on earlier years.")
        st.dataframe(tbl, hide_index=True, use_container_width=True)
        st.caption(f"For scale: assuming no change gives a 5-day change error of {w['zero_change_mae_d5']:,.0f} MMcf/d in winter "
                   f"and {y['zero_change_mae_d5']:,.0f} over the full year.")
        if bt:
            r = bt["revision"]
            st.markdown(f"**Back-test on archived EC-ens runs** — {bt['period']}, model fitted only on data before "
                        f"{bt['fitted_before']}; {bt['n_run_days']} days, 00Z vs 12Z cycle, compared with LSEG's ECMWF-ens demand forecast.")
            lead = pd.DataFrame([
                {"Lead": k, "Revision corr. vs LSEG": f"{v['corr']:.2f}", "Same sign as LSEG": f"{v['sign_agree']:.0%}",
                 "Forecast error, ours": f"{bt['forecast_skill'][k]['mae_ours']:,.0f}",
                 "Forecast error, LSEG": f"{bt['forecast_skill'][k]['mae_lseg']:,.0f}"}
                for k, v in r["by_lead"].items()])
            st.dataframe(lead, hide_index=True, use_container_width=True)
            st.caption(f"All leads: revision correlation {r['corr']:.2f}, same sign on large revisions {r['sign_agree_big']:.0%}, "
                       f"window-average correlation {r['window_corr']:.2f}. Forecast errors are MMcf/d after removing each "
                       "source's average bias over the winter.")


def _render_ldz_v2(model) -> None:
    from _ldz_v2 import regrid_windows, city_indices, run_changes
    from _ldz_cities import CITY_DF
    sp = model.spec
    hist_raw, runs_raw = load_ldz_v2_inputs()
    if runs_raw.empty or runs_raw["run_rank"].nunique() < 2:
        raise RuntimeError("fewer than two EC-ens runs available")
    rg = lambda df: regrid_windows(df, sp["day_start_hour_utc"], sp["ts_is_window_end"])
    hist_ind = city_indices(rg(hist_raw[["lat", "lon", "ts", "t"]]))
    runs_ind = city_indices(rg(runs_raw[["run_rank", "lat", "lon", "ts", "t"]]), extra_keys=["run_rank"])
    run_inds = {int(k): g.droplevel("run_rank") for k, g in runs_ind.groupby(level="run_rank")}
    oldest = run_inds[max(run_inds)]
    seed = pd.concat([hist_ind, oldest[~oldest.index.isin(hist_ind.index)]]).sort_index()
    run_ts = runs_raw.groupby("run_rank")["run_ts"].first()
    cyc = lambda t: "12Z" if t.hour >= 15 else "00Z"
    labels = {k: f"{t:%d %b} {cyc(t)}" for k, t in run_ts.items()}
    change = run_changes(model, seed, run_inds, labels, RUN_WINDOWS, start_day=run_ts[1].floor("D"))
    if change.empty:
        raise RuntimeError("runs have no forecast days in common")
    st.caption(
        f"v2 — gas-weighted temperatures at {len(CITY_DF)} US cities (Meteomatics ERA5 / EC-ens), regional heating "
        f"curves + power-burn cooling, fitted {sp['fitted_on']} on {sp['fit_start'][:4]}–{sp['fit_end'][:4]} LSEG demand "
        f"(year-round). Day 0 = {run_ts[1]:%d %b}. Runs: " + ", ".join(labels[k] for k in sorted(labels)) + "."
    )
    _ldz_change_section(change, list(_LDZ_SERIES_COLORS),
                        "Regional bars + power burn sum to the L48 bar. 12Z and 00Z runs are put on the same days "
                        "before comparing, so the change is the forecast changing, not the window shifting.")
    _ldz_performance(sp)


def _render_ldz_v1() -> None:
    from _ldz_model import LdzModel, run_demand_change
    model = LdzModel.load()
    if model is None:
        st.warning("No model file found — run fit_ldz_v2.py (or fit_ldz_model.py for v1).")
        return
    st.caption(f"v1 — per-PADD HDD (box averages), winter only, fitted {model.spec['fitted_on']}. "
               "Uses the dashboard's HDD tables, whose day labels are ~1 day late and whose 12Z runs are "
               "half a day off the 00Z runs: treat Latest-vs-12h changes with care.")
    season_df, run_df = load_hdd_season(), load_hdd_run_comparison()
    if run_df.empty or not is_in_hdd_season(run_df["delivery_date"].min()):
        st.info("No in-season model-run data available.")
        return
    change = run_demand_change(model, season_df, run_df, RUN_WINDOWS)
    if change.empty:
        st.info("Not enough overlapping runs to compute a change.")
        return
    _ldz_change_section(change, ["US L48"] + model.padds, "Per-PADD bars sum to the L48 bar.")


def render_ldz_change():
    """Run-over-run change in modelled US L48 gas demand (MMcf/d). v2 if its model and inputs
    are available, otherwise the v1 PADD model."""
    from _ldz_v2 import LdzModelV2
    st.markdown("#### US GAS DEMAND — MODELLED CHANGE BETWEEN RUNS  ·  BETA")
    st.caption("How much each new EC-ens run moves US L48 gas demand versus the previous run — not the demand level.")
    model = LdzModelV2.load()
    if model is not None:
        try:
            _render_ldz_v2(model)
            return
        except Exception as e:
            st.warning(f"v2 inputs unavailable ({e}) — falling back to the v1 PADD model.")
    try:
        _render_ldz_v1()
    except Exception as e:
        st.error(f"Failed to load HDD data: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
from datetime import datetime, timezone

_now_utc = datetime.now(timezone.utc)
_refresh_hour = _now_utc.strftime("%H:%M UTC")
_refresh_date = _now_utc.strftime("%d %b %Y")

# Branded header
st.markdown(f"""
<div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:4px;">
    <div>
        <span style="font-size:1.7rem; font-weight:800; letter-spacing:-0.03em; color:var(--text-primary);">
            Global Weather</span>
        <span style="font-size:1.7rem; font-weight:300; letter-spacing:-0.03em; color:var(--text-muted); margin-left:8px;">
            Dashboard</span>
    </div>
    <div style="display:flex; align-items:center; gap:12px;">
        <span style="display:inline-flex; align-items:center; gap:6px; padding:4px 12px;
            background:#e9f7e9; border:1px solid rgba(12,163,12,0.28);
            border-radius:999px; font-size:0.72rem; font-weight:600; color:#0f5c0f;">
            <span style="width:6px;height:6px;background:#0ca30c;border-radius:50%;display:inline-block;"></span>
            Live
        </span>
        <span style="font-size:0.72rem; color:var(--text-muted); font-family:'JetBrains Mono',monospace;">
            {_refresh_date} &middot; {_refresh_hour}
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# OVERVIEW — one headline per topic, with its status in words
# ══════════════════════════════════════════════════════════════════════════════
_TILE_CLASS = {"good": "kpi-card-good", "warning": "kpi-card-warning", "critical": "kpi-card-critical",
               "warm": "kpi-card-warm", "cool": "kpi-card-cool"}


def _tile(label: str, value: str = "N/A", note: str = "unavailable", level: str = "neutral") -> str:
    """Headline tile. The state is always written in `note` — colour only reinforces it."""
    cls = _TILE_CLASS.get(level, "kpi-card-neutral")
    return (f'<div class="kpi-card {cls}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-delta kpi-delta-flat">{note}</div></div>')


def _tile_row(title: str, tiles: list, links: list) -> None:
    """One theme: heading, its tiles, and links straight to the pages behind them."""
    st.markdown(f"##### {title}")
    cols = st.columns(len(tiles))
    for col, (label, build) in zip(cols, tiles):
        with col:
            try:
                html = build(label)
            except Exception:
                html = None
            st.markdown(html or _tile(label), unsafe_allow_html=True)
    link_cols = st.columns(max(len(links), 4))
    for col, page_key in zip(link_cols, links):
        with col:
            st.page_link(NAV_PAGES[page_key], label=f"Open {NAV_PAGES[page_key].title}")


def _tile_us_hdd(label):
    us = build_weighted_us_frames(load_hdd_season(), load_hdd_normal_daily(),
                                  load_hdd_season_history(), load_hdd_run_comparison())
    fcst, avg = _forecast_vs_10yr(us["season"], us["history"], "padd_region", US_WEIGHTED_LABEL)
    if fcst is None:
        return None
    if not avg:
        return _tile(label, f"{fcst:.0f} HDD", "next 14 days")
    pct = 100.0 * (fcst - avg) / avg
    word, level = ("near the 10-yr average", "neutral") if abs(pct) < 5 else \
        (("colder than the 10-yr average", "cool") if pct > 0 else ("warmer than the 10-yr average", "warm"))
    return _tile(label, f"{fcst:.0f} HDD", f"next 14 days · {pct:+.0f}% · {word}", level)


def _tile_asia(region):
    def build(label):
        a = coal_views.season_anomaly(region)
        if a is None:
            return None
        colder = (a["anomaly"] > 0) == (a["mode"] == "HDD")
        pct = 100.0 * a["anomaly"] / a["normal"] if a["normal"] else 0.0
        word, level = ("near normal", "neutral") if abs(pct) < 3 else \
            (("colder than normal", "cool") if colder else ("warmer than normal", "warm"))
        return _tile(label, f"{a['total']:,.0f} {a['mode']}", f"season to date · {pct:+.0f}% · {word}", level)
    return build


def _tile_rain(load_fn):
    def build(label):
        fc = summarize_panama_precip(load_fn()).get("forecast")
        if not fc or fc.get("departure_pct") is None:
            return None
        pct = fc["departure_pct"]
        word, level = ("near normal", "neutral") if abs(pct) < PANAMA_PRECIP_NEAR_NORMAL_PCT else \
            (("wetter than normal", "cool") if pct > 0 else ("drier than normal", "warning"))
        return _tile(label, f"{fc['actual_mm']:.0f} mm", f"next {fc['days']} days · {pct:+.0f}% · {word}", level)
    return build


def _tile_india(label):
    df = load_india_precip_anomaly()
    fc = df[df["precip_forecast_mm"].notna() & df["precip_clim_mm"].notna()]
    if fc.empty or fc["precip_clim_mm"].sum() <= 0:
        return None
    days = fc["delivery_date"].nunique()
    n_sub = max(fc["subregion"].nunique(), 1)
    pct = 100.0 * (fc["precip_forecast_mm"].sum() - fc["precip_clim_mm"].sum()) / fc["precip_clim_mm"].sum()
    word, level = ("near normal", "neutral") if abs(pct) < PANAMA_PRECIP_NEAR_NORMAL_PCT else \
        (("wetter than normal", "cool") if pct > 0 else ("drier than normal", "warning"))
    return _tile(label, f"{fc['precip_forecast_mm'].sum() / n_sub:.0f} mm",
                 f"next {days} days, sub-region mean · {pct:+.0f}% · {word}", level)


def _tile_gatun(label):
    hist_df, _ = load_gatun_lake_levels()
    if hist_df.empty:
        return None
    level_ft = float(hist_df.sort_values("date")["level_ft"].iloc[-1])
    status, card_class = _gatun_status(level_ft)
    level = {"kpi-card-good": "good", "kpi-card-warning": "warning"}.get(card_class, "critical")
    return _tile(label, f"{level_ft:.1f} ft", status, level)


def _tile_kaub(label):
    _, cm = coal_views._fetch_kaub_level_cached()
    if cm is None:
        return None
    status, level = ("Normal navigation", "good") if cm >= 200 else \
        ("Constrained loading", "warning") if cm >= 130 else \
        ("Restricted", "critical") if cm >= 78 else ("Critical low water", "critical")
    return _tile(label, f"{cm:.0f} cm", status, level)


def _tile_padd3(label):
    df = load_padd3_coastal_temps()
    fc = df[df["source"] == "forecast"]
    if fc.empty:
        return None
    cold = fc[fc["temperature_c"] <= FREEZE_THRESHOLD_C]["city"].unique()
    if len(cold):
        return _tile(label, f"{len(cold)} terminal(s)", "freeze forecast: " + ", ".join(cold), "critical")
    return _tile(label, f"{fc['temperature_c'].min():.0f}°C", "coldest forecast day · no freeze", "good")


def _tile_nafrica(label):
    df = load_nafrica_wind()
    fc = df[df["source"] == "forecast"]
    if fc.empty:
        return None
    gale = fc[fc["pct_above_gale"] >= 10.0]["city"].unique()
    if len(gale):
        return _tile(label, f"{len(gale)} port(s)", "gale risk: " + ", ".join(gale), "critical")
    return _tile(label, "No gale risk", f"under 10% of members ≥{WIND_GALE_MS:.0f} m/s", "good")


def _tile_storms(label):
    storms, _ = coal_views.load_hurricane_data()
    if not storms:
        return _tile(label, "None active", "no tropical cyclones reported", "good")
    top = max(storms, key=lambda s: s["wind_kt"])
    level = "critical" if top["wind_kt"] >= 64 else "warning"
    return _tile(label, f"{len(storms)} active", f"strongest: {top['name']} · {top['category']} · {top['wind_kt']} kt",
                 level)


def render_overview():
    st.markdown("#### OVERVIEW")
    st.caption("One headline per topic. Colour repeats the status written on each tile; "
               "open a page for the detail.")

    # Everything from the warehouse is fetched together, then the live external
    # feeds (canal, Rhine, storm centres) — those can be slow, so they come last.
    with st.spinner("Loading headlines…"):
        prefetch(
            load_hdd_season, load_hdd_normal_daily, load_hdd_season_history, load_hdd_run_comparison,
            lambda: [coal_views.season_anomaly(r) for r in ("Japan", "South Korea", "China North")],
            coal_views.load_three_gorges_precip_frame, load_india_precip_anomaly,
            lambda: load_watershed_precip_anomaly("kalimantan_precip_anomaly"),
            load_padd3_coastal_temps, load_nafrica_wind,
        )
    _tile_row("Demand", [
        ("US L48 (gas-weighted)", _tile_us_hdd),
        ("Japan", _tile_asia("Japan")),
        ("South Korea", _tile_asia("South Korea")),
        ("China North", _tile_asia("China North")),
    ], ["us-hdd", "asia-hdd", "regional-degree-days"])
    _tile_row("Hydro — rainfall into the reservoirs", [
        ("Three Gorges", _tile_rain(coal_views.load_three_gorges_precip_frame)),
        ("India", _tile_india),
        ("Kalimantan", _tile_rain(lambda: load_watershed_precip_anomaly("kalimantan_precip_anomaly"))),
    ], ["three-gorges", "india", "kalimantan"])
    with st.spinner("Loading live feeds…"):
        prefetch(load_gatun_lake_levels, coal_views._fetch_kaub_level_cached, coal_views.load_hurricane_data)
    _tile_row("Logistics", [
        ("Panama Canal — Gatun Lake", _tile_gatun),
        ("Rhine — Kaub", _tile_kaub),
        ("PADD 3 terminals", _tile_padd3),
        ("N. Africa ports", _tile_nafrica),
    ], ["panama-canal", "rhine-kaub", "padd3-coastal", "nafrica-wind"])
    _tile_row("Hazards", [("Tropical cyclones", _tile_storms)], ["tropical-cyclones", "anomaly-maps"])


# ══════════════════════════════════════════════════════════════════════════════
# NAVIGATION — grouped by weather theme, not by desk
# ══════════════════════════════════════════════════════════════════════════════
# Pages with more than one view get a horizontal switch at the top of the page.
PAGE_VIEWS = {
    "us-hdd": ["Forecast", "Season so far"],
    "asia-hdd": coal_views.DD_VIEWS,
    "regional-degree-days": coal_views.DD_VIEWS,
    "tropical-cyclones": HURRICANE_VIEWS,
}


def _with_views(key: str, renderer):
    def _page():
        view = st.radio("View", PAGE_VIEWS[key], horizontal=True, key=f"view_{key}",
                        label_visibility="collapsed")
        renderer(view)
    return _page


# section -> [(url key, title, icon, renderer)]
NAV = {
    "": [("overview", "Overview", ":material/dashboard:", render_overview)],
    "Demand": [
        ("us-hdd", "US HDD", ":material/ac_unit:", render_us_hdd),
        ("asia-hdd", "Asia HDD", ":material/public:", render_asia_hdd),
        ("regional-degree-days", "Regional Degree Days", ":material/thermostat:",
         coal_views.render_regional_degree_days),
    ],
    "Hydro": [
        ("three-gorges", "Three Gorges", ":material/water:", render_three_gorges),
        ("india", "India", ":material/rainy:", render_india_precip),
        ("kalimantan", "Kalimantan", ":material/water_drop:", render_kalimantan),
    ],
    "Logistics": [
        ("panama-canal", "Panama Canal", ":material/directions_boat:", render_gatun_lake),
        ("rhine-kaub", "Rhine — Kaub", ":material/waves:", coal_views.render_kaub_levels),
        ("padd3-coastal", "PADD 3 Coastal", ":material/severe_cold:", render_padd3_coastal),
        ("nafrica-wind", "N. Africa Wind", ":material/air:", render_nafrica_wind),
    ],
    "Hazards & Maps": [
        ("tropical-cyclones", "Tropical Cyclones", ":material/cyclone:", render_hurricanes),
        ("anomaly-maps", "Anomaly Maps", ":material/map:", coal_views.render_anomaly_maps),
    ],
    "AI Briefs": [
        ("lpg-brief", "LPG Brief", ":material/auto_awesome:", render_lpg_brief),
        ("coal-brief", "Coal Brief", ":material/auto_awesome:",
         lambda: coal_views.render_coal_brief(_get_az_credentials)),
    ],
}
if ENABLE_LDZ_MODEL:
    NAV["Demand"].append(("us-demand-beta", "US Demand Δ (beta)", ":material/query_stats:", render_ldz_change))

NAV_PAGES: dict = {}
_sections: dict = {}
for _section, _entries in NAV.items():
    for _key, _title, _icon, _renderer in _entries:
        _fn = _with_views(_key, _renderer) if _key in PAGE_VIEWS else _renderer
        NAV_PAGES[_key] = st.Page(_fn, title=_title, icon=_icon, url_path=_key, default=(_key == "overview"))
        _sections.setdefault(_section, []).append(NAV_PAGES[_key])

st.navigation(_sections).run()
