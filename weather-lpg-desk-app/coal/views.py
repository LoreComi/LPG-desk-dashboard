"""Coal-desk views of the Global Weather Dashboard.

Ported from weather-coal-desk-app/app_v2.py. Degree-day pages keep the coal
desk's region definitions (coal/config.py), population weights and chart style
— that is deliberate, see coal/style.py. Page chrome (KPI cards, CSS) comes from
the shared _style module loaded by app.py.

Not ported: the coal Gatun Lake tab (the Panama Canal page in app.py is a
superset of it) and the standalone watershed charts (the Hydro pages share one
watershed block in app.py).
"""
from __future__ import annotations

import traceback
from datetime import datetime, timedelta
from functools import partial

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .brief import (
    EU_REGIONS, CHINA_REGIONS, ASIA_REGIONS,
    generate_coal_brief, brief_to_html_bullets, fetch_kaub_levels,
)
from .charts import (
    make_cumulative_cdd_chart, make_forecast_temperature_chart, make_forecast_cdd_deviation_chart,
)
from .config import (
    REGION_MAP, HIST_START_YEAR, HIST_END_YEAR, CDD_SEASON_START, HDD_SEASON_START,
    TABLE_FCST, TABLE_FCST_VAREPS, region_mode, current_season_year,
)
from .data import (
    load_historical, load_forecast, load_precomputed_cdd, prefetch,
    compute_cumulative, compute_normal, compute_five_year_avg,
    load_precomputed_historical, load_current_year_cdd, as_degree_days,
    load_all_historical_cumulative, compute_similar_years,
    load_watershed_precip, load_hurricane_data, MAP_REGIONS,
    load_current_year_cdd_bulk, load_forecast_spread_bulk, compute_ensemble_spread,
    compute_daily_cdd_climatology_v2, compute_daily_cdd_five_year_avg,
    compute_temperature_climatology_simple,
)
from .maps import render_tile_row

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CLIM_PERIOD = f"{HIST_START_YEAR}–{HIST_END_YEAR}"
HDD_WINDOW = f"HDD from {HDD_SEASON_START[1]} {_MONTHS[HDD_SEASON_START[0] - 1]}"
CDD_WINDOW = f"CDD from {CDD_SEASON_START[1]} {_MONTHS[CDD_SEASON_START[0] - 1]}"

# The Asia HDD page: Japan, South Korea and China (coal desk's North / Central /
# South split), all on the coal desk's definitions and charts. Every other coal
# region is offered on the regional page.
ASIA_DD_REGIONS = [r for r in ("Japan", "South Korea", "China North", "China Central", "China South")
                   if r in REGION_MAP]
OTHER_DD_REGIONS = [r for r in REGION_MAP if r not in ASIA_DD_REGIONS]
DEFAULT_OTHER_DD_REGIONS = [r for r in ("India", "Germany", "France") if r in OTHER_DD_REGIONS]


def kpi_card(label, value, unit, delta=None, card_class=""):
    val_str = f"{value:+.1f}" if isinstance(value, (int, float)) and not np.isnan(value) else "N/A"
    delta_html = ""
    if delta is not None and not np.isnan(delta):
        d_class = "kpi-delta-up" if delta > 0 else ("kpi-delta-down" if delta < 0 else "kpi-delta-flat")
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "●")
        delta_html = f'<div class="kpi-delta {d_class}">{arrow} {abs(delta):.1f} vs normal</div>'
    return f'<div class="kpi-card {card_class}"><div class="kpi-label">{label}</div><div class="kpi-value">{val_str} {unit}</div>{delta_html}</div>'


# ─── Degree days: shared, cached building blocks ─────────────────────────────────
def _region_rows(bulk: pd.DataFrame, region: str, fallback) -> pd.DataFrame:
    """One region's rows out of an all-regions table (one statement shared by every
    region and page); falls back to the per-region query if the bulk load is empty."""
    if bulk is None or bulk.empty or 'region' not in bulk.columns or region not in bulk['region'].values:
        return fallback(region)
    out = bulk[bulk['region'] == region].drop(columns=['region'])
    return out.sort_values(['model', 'date'] if 'model' in out.columns else 'date').reset_index(drop=True)


def _safe(loader) -> pd.DataFrame:
    try:
        return loader()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False, max_entries=64)
def _region_history(region: str, mode: str, season_year: int) -> tuple:
    """Everything the season chart derives from the 2000+ history for one region:
    (daily degree days, previous-season curve, normal, 5-yr average, every past season).

    This is ~80 season slices per region and used to be recomputed on every rerun
    for every selected region. `mode` and `season_year` are part of the key so the
    cache rolls over by itself when the season flips.
    """
    hist_df = as_degree_days(_region_rows(_safe(load_precomputed_historical), region, load_historical), region)
    region_cdd = (hist_df[['date', 'cdd']].sort_values('date').reset_index(drop=True)
                  if not hist_df.empty else pd.DataFrame(columns=['date', 'cdd']))
    return (
        region_cdd,
        compute_cumulative(region_cdd, season_year - 1, region),
        compute_normal(region_cdd, region),
        compute_five_year_avg(region_cdd, region),
        load_all_historical_cumulative(region_cdd, region),
    )


def season_anomaly(region: str, regions_key: tuple | None = None) -> dict | None:
    """Season-to-date degree days vs normal for one region — the Overview tile number.

    regions_key: the region group whose bulk load to reuse (defaults to the Asia
    page's, so the tile and the page share one cached statement pair).
    """
    mode = region_mode(region).upper()
    season_year = current_season_year(region)
    _, _, normal, _, _ = _region_history(region, mode, season_year)
    bulk = load_current_year_cdd_bulk(regions_key or tuple(sorted(ASIA_DD_REGIONS)))
    if bulk.empty or region not in bulk['region'].values or normal.empty:
        return None
    current = bulk[bulk['region'] == region][['date', 'cdd']].sort_values('date')
    cum = compute_cumulative(current, season_year, region)
    cum = cum[cum['date'] <= pd.Timestamp.today().normalize()]
    if cum.empty:
        return None
    n_days = len(cum)
    at_day = normal.loc[normal['day_of_season'] == n_days, 'mean']
    normal_val = float(at_day.iloc[0]) if len(at_day) else float(normal['mean'].iloc[-1])
    total = float(cum['cumulative_cdd'].iloc[-1])
    return {'mode': mode, 'total': total, 'normal': normal_val, 'anomaly': total - normal_val}


# ─── Degree days: season to date ─────────────────────────────────────────────────
def render_degree_days(regions: list, default: list, key: str):
    """Season-to-date cumulative degree days (coal-desk regions, weights and charts)."""
    st.caption(
        f"Population-weighted degree days. Regions with a clear seasonality show **{HDD_WINDOW}** "
        f"and **{CDD_WINDOW}**; other regions stay on CDD. Includes ecmwf-ens (14d) forecast. "
        f"Normal = {CLIM_PERIOD}."
    )

    selected = st.multiselect("Regions", regions, default, label_visibility="collapsed",
                              key=f"{key}_dd_regions")
    if not selected:
        st.info("Select at least one region.")
        return

    summary_rows = []

    # The three inputs are independent statements: fetch them at the same time.
    regions_key = tuple(sorted(selected))
    prefetch(load_precomputed_historical,
             partial(load_current_year_cdd_bulk, regions_key),
             partial(load_forecast_spread_bulk, regions_key))

    # ── Current year: ERA5 actuals + ENS forecast, all regions in two queries ─
    try:
        current_year_bulk = load_current_year_cdd_bulk(tuple(sorted(selected)))
    except Exception:
        current_year_bulk = pd.DataFrame(columns=['date', 'cdd', 'region'])

    # ── Ensemble spread: one bulk query for all selected regions ──────────────
    try:
        spread_bulk = load_forecast_spread_bulk(tuple(sorted(selected)))
    except Exception:
        spread_bulk = pd.DataFrame()

    # ── First pass: compute each region's chart + summary stats ───────────────
    figs = []  # (region, fig) on success, (region, error_str) on failure
    for region in selected:
        try:
            mode = region_mode(region).upper()
            season_year = current_season_year(region)
            # History-derived curves (normal, 5-yr avg, past seasons) — cached per region
            region_cdd, cum_prev, normal, five_yr, all_hist_cum = _region_history(
                region, mode, season_year)

            # Current year: use bulk result (ERA5 actuals + ENS gap-fill), fallback per-region
            if not current_year_bulk.empty and region in current_year_bulk['region'].values:
                combined = current_year_bulk[current_year_bulk['region'] == region][['date', 'cdd']].sort_values('date').reset_index(drop=True)
            else:
                combined = load_current_year_cdd(region)

            cum_current = compute_cumulative(combined, season_year, region)
            sim_years = compute_similar_years(region_cdd, cum_current, region)

            # Ensemble uncertainty band on the forecast portion
            ensemble_spread = compute_ensemble_spread(spread_bulk, region, cum_current)

            fig = make_cumulative_cdd_chart(
                region, cum_current, cum_prev, normal, season_year,
                all_historical_cumulative=all_hist_cum,
                similar_years=sim_years,
                ensemble_spread=ensemble_spread,
                five_year_avg=five_yr,
            )
            figs.append((region, fig))

            total = float(cum_current['cumulative_cdd'].iloc[-1]) if not cum_current.empty else 0.0
            n_days = len(cum_current)

            def _at_day(stats_df):
                if stats_df.empty or n_days == 0:
                    return 0.0
                v = stats_df.loc[stats_df['day_of_season'] == n_days, 'mean'].values
                return float(v[0]) if len(v) else float(stats_df['mean'].iloc[-1])

            normal_val = _at_day(normal)
            five_val = _at_day(five_yr)
            summary_rows.append({
                'Region': region, 'Type': mode, 'Degree days': total, 'Normal': normal_val,
                'Anomaly': total - normal_val, '5yr Avg': five_val,
                'vs 5yr': total - five_val,
            })
        except Exception as e:
            figs.append((region, f"{e}"))

    # ── Season summary at the TOP ─────────────────────────────────────────────
    if summary_rows:
        st.markdown("#### SEASON SUMMARY")
        kpi_cols = st.columns(min(len(summary_rows), 6))
        for i, row in enumerate(summary_rows[:6]):
            a = row['Anomaly']
            with kpi_cols[i]:
                # More CDD = warmer, more HDD = colder
                warm = (a > 0) == (row['Type'] == 'CDD')
                st.markdown(kpi_card(f"{row['Region']} ({row['Type']})", a, "°C·d", card_class="kpi-card-warm" if warm else "kpi-card-cool"), unsafe_allow_html=True)

        disp = pd.DataFrame(summary_rows)
        disp = disp.assign(
            **{'Degree days': disp['Degree days'].map(lambda v: f"{v:.0f}")},
            Normal=disp['Normal'].map(lambda v: f"{v:.0f}"),
            Anomaly=disp['Anomaly'].map(lambda v: f"{v:+.0f}"),
            **{'5yr Avg': disp['5yr Avg'].map(lambda v: f"{v:.0f}"),
               'vs 5yr': disp['vs 5yr'].map(lambda v: f"{v:+.0f}")},
        )[['Region', 'Type', 'Degree days', 'Normal', 'Anomaly', '5yr Avg', 'vs 5yr']]
        st.dataframe(disp, use_container_width=True, hide_index=True)
        st.markdown("---")

    # ── Cumulative CDD charts ─────────────────────────────────────────────────
    cols = st.columns(2)
    for idx, (region, fig) in enumerate(figs):
        with cols[idx % 2]:
            if isinstance(fig, str):
                st.error(f"{region}: {fig}")
            else:
                st.plotly_chart(fig, use_container_width=True)


# ─── Degree days: forecast ───────────────────────────────────────────────────────
_FCST_MODEL_LABELS = {'ecmwf-ens': 'ENS (14d)', 'ecmwf-vareps': 'vareps (44d)'}


def render_degree_day_forecast(regions: list, default: list, key: str):
    """Forecast degree days vs normal (coal-desk regions, weights and charts)."""
    st.caption(
        f"ECMWF-ENS (14d) · ECMWF-vareps (44d) vs ERA5 climatology {CLIM_PERIOD}. "
        f"Regions with a clear seasonality show **{HDD_WINDOW}** and **{CDD_WINDOW}**. "
        "Bars = daily degree-day anomaly vs normal · **Red/orange = more CDD / HDD** · **Blue/purple = fewer**."
    )

    selected = st.multiselect(
        "Regions", regions, default,
        label_visibility="collapsed", key=f"{key}_fcst_regions",
    )
    if not selected:
        st.info("Select at least one region.")
        return

    ens_rows = []       # ENS rows (one per region) — also drives KPI cards
    vareps_rows = []    # vareps rows (one per region)
    other_rows = []     # fallback when the forecast has no model column
    figs = []           # (region, fig_temp, fig_dev) on success, (region, err) on failure

    # History + forecast for every region in two statements (run together, and
    # shared with the season view) instead of two statements per region.
    prefetch(load_precomputed_historical, load_precomputed_cdd)
    hist_all = _safe(load_precomputed_historical)
    fcst_all = _safe(load_precomputed_cdd)

    # ── First pass: build each region's charts + per-model summary rows ────────
    for region in selected:
        try:
            mode = region_mode(region).upper()
            # HDD-mode regions: 'cdd' columns are rebuilt as HDD from region temperature
            hist_df = as_degree_days(_region_rows(hist_all, region, load_historical), region)
            fcst_df = as_degree_days(_region_rows(fcst_all, region, load_forecast), region)

            if fcst_df.empty:
                figs.append((region, "No forecast data."))
                continue

            clim_temp = compute_temperature_climatology_simple(hist_df)
            clim_cdd = compute_daily_cdd_climatology_v2(hist_df)
            clim_cdd_5yr = compute_daily_cdd_five_year_avg(hist_df)

            has_model = 'model' in fcst_df.columns
            if has_model:
                fcst_temp = fcst_df[['date', 'model', 'temperature']].copy()
                fcst_cdd_df = fcst_df[['date', 'model', 'cdd']].copy()
            else:
                fcst_temp = fcst_df[['date', 'temperature']].copy()
                fcst_cdd_df = fcst_df[['date', 'cdd']].copy()

            fig_temp = make_forecast_temperature_chart(region, fcst_temp, clim_temp)
            fig_dev = make_forecast_cdd_deviation_chart(region, fcst_cdd_df, clim_cdd)
            figs.append((region, fig_temp, fig_dev))

            # Per-model summary stats (forecast total vs normal AND vs 5-yr avg)
            if not clim_cdd.empty:
                model_list = fcst_df['model'].unique().tolist() if has_model else ['forecast']
                for model in model_list:
                    mdf = (fcst_df[fcst_df['model'] == model][['date', 'cdd']].copy()
                           if has_model else fcst_df[['date', 'cdd']].copy())
                    if mdf.empty:
                        continue
                    mdf['day_of_year'] = pd.to_datetime(mdf['date']).dt.day_of_year
                    merged = mdf.merge(clim_cdd[['day_of_year', 'mean_cdd']], on='day_of_year', how='left')
                    merged = merged.merge(
                        clim_cdd_5yr[['day_of_year', 'mean_cdd']].rename(columns={'mean_cdd': 'mean_cdd_5yr'}),
                        on='day_of_year', how='left',
                    )
                    total_fcst = float(merged['cdd'].sum())
                    total_normal = float(merged['mean_cdd'].fillna(0).sum())
                    total_5yr = float(merged['mean_cdd_5yr'].fillna(0).sum())
                    row = {
                        'Region': region,
                        'Type': mode,
                        'Model': _FCST_MODEL_LABELS.get(model, model),
                        'Fcst DD': total_fcst,
                        'Normal DD': total_normal,
                        'Dev vs Normal': total_fcst - total_normal,
                        '5yr Avg DD': total_5yr,
                        'Dev vs 5yr': total_fcst - total_5yr,
                        'Days': len(merged),
                    }
                    if model == 'ecmwf-ens':
                        ens_rows.append(row)
                    elif model == 'ecmwf-vareps':
                        vareps_rows.append(row)
                    else:
                        other_rows.append(row)

        except Exception as e:
            figs.append((region, f"{e}\n{traceback.format_exc()}"))

    # ── Forecast summary at the TOP (ENS models first, then vareps) ───────────
    all_rows = ens_rows + vareps_rows + other_rows
    if all_rows:
        st.markdown(
            "#### FORECAST SUMMARY  <span style='font-size:0.75rem;color:#6b7280;font-weight:400'>"
            f"vs {CLIM_PERIOD} normal &amp; trailing 5-yr avg · ENS (14d) then vareps (44d)</span>",
            unsafe_allow_html=True,
        )

        kpi_source = ens_rows or other_rows
        if kpi_source:
            kpi_cols = st.columns(min(len(kpi_source), 6))
            for i, row in enumerate(kpi_source[:6]):
                dev = row['Dev vs Normal']
                # More CDD = warmer, more HDD = colder
                cls = "kpi-card-warm" if (dev > 0) == (row['Type'] == 'CDD') else "kpi-card-cool"
                with kpi_cols[i]:
                    st.markdown(kpi_card(f"{row['Region']} ({row['Type']})", dev, "°C·d vs normal", card_class=cls), unsafe_allow_html=True)

        disp = pd.DataFrame(all_rows)
        for col, fmt in [('Fcst DD', '{:.0f}'), ('Normal DD', '{:.0f}'), ('5yr Avg DD', '{:.0f}'),
                         ('Dev vs Normal', '{:+.0f}'), ('Dev vs 5yr', '{:+.0f}')]:
            disp[col] = disp[col].map(lambda v, f=fmt: f.format(v))
        disp = disp[['Region', 'Type', 'Model', 'Fcst DD', 'Normal DD', 'Dev vs Normal',
                     '5yr Avg DD', 'Dev vs 5yr', 'Days']]
        st.dataframe(disp, use_container_width=True, hide_index=True)
        st.markdown("---")

    # ── Per-region forecast charts ────────────────────────────────────────────
    cols = st.columns(2)
    for idx, item in enumerate(figs):
        region = item[0]
        with cols[idx % 2]:
            if len(item) == 2:  # error or warning string
                msg = item[1]
                if msg.startswith("No forecast data"):
                    st.warning(f"{region}: {msg}")
                else:
                    st.error(f"{region}: {msg.splitlines()[0]}")
                    with st.expander("Details"):
                        st.text(msg)
                continue
            _, fig_temp, fig_dev = item
            st.markdown(
                f'<div style="font-size:0.85rem;font-weight:700;color:#1d4ed8;'
                f'letter-spacing:0.04em;text-transform:uppercase;'
                f'padding:4px 0 2px;border-bottom:2px solid #e2e8f0;margin-bottom:4px">'
                f'{region}</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(fig_temp, use_container_width=True)
            st.plotly_chart(fig_dev, use_container_width=True)


# ─── Degree-day pages ────────────────────────────────────────────────────────────
DD_VIEWS = ["Season so far", "Forecast"]


def render_asia_degree_days(view: str = "Season so far"):
    """Japan, South Korea, China North / Central / South — one block, one presentation."""
    if view == "Forecast":
        render_degree_day_forecast(ASIA_DD_REGIONS, ASIA_DD_REGIONS, key="asia")
    else:
        render_degree_days(ASIA_DD_REGIONS, ASIA_DD_REGIONS, key="asia")


def render_regional_degree_days(view: str = "Season so far"):
    st.markdown(f"#### REGIONAL DEGREE DAYS — {view.upper()}")
    if view == "Forecast":
        render_degree_day_forecast(OTHER_DD_REGIONS, DEFAULT_OTHER_DD_REGIONS, key="regional")
    else:
        render_degree_days(OTHER_DD_REGIONS, DEFAULT_OTHER_DD_REGIONS, key="regional")


# ─── Anomaly maps ────────────────────────────────────────────────────────────────
def _near_term_periods() -> list:
    today_d = datetime.now().date()
    out = []
    for i in range(3):
        start, end = today_d + timedelta(days=i * 5), today_d + timedelta(days=(i + 1) * 5 - 1)
        out.append((f"{start:%d %b} – {end:%d %b}", start, end))
    return out


def render_anomaly_maps():
    st.markdown("#### FORECAST ANOMALY MAPS")
    # The gridded climatology is a static sandbox table built from ERA5 2000-2024.
    st.caption("Gridded forecast deviation from ERA5 climatology (2000–2024). "
               "Near term: ECMWF-ENS (14d). Extended weeks 3–6 (Temperature): ECMWF-vareps (44d).")

    ctrl1, ctrl2 = st.columns([3, 1])
    with ctrl1:
        map_region = st.selectbox("Region", list(MAP_REGIONS.keys()), key="map_region")
    with ctrl2:
        variable = st.radio("Variable", ["Temperature", "Precipitation"], horizontal=True, key="map_var")

    overlay = map_region == 'East Asia' and variable == 'Precipitation'

    st.markdown("###### NEAR TERM — DAYS 1–15  ·  ECMWF-ENS")
    with st.spinner("Loading maps…"):
        ok = render_tile_row(map_region, variable, _near_term_periods(),
                             source_table=TABLE_FCST if variable == "Temperature" else None,
                             overlay_three_gorges=overlay)
    if not ok:
        st.warning("No near-term forecast grid available for this region.")

    # Extended range is temperature only — vareps precipitation is not ingested.
    if variable == "Temperature":
        st.markdown("###### EXTENDED RANGE — WEEKS 3–6  ·  ECMWF-vareps (44d)")
        today_d = datetime.now().date()
        weeks = []
        for wk in (3, 4, 5, 6):
            start, end = today_d + timedelta(days=7 * (wk - 1)), today_d + timedelta(days=7 * wk - 1)
            weeks.append((f"Week {wk}: {start:%d %b} – {end:%d %b}", start, end))
        with st.spinner("Loading extended-range maps…"):
            ok = render_tile_row(map_region, variable, weeks, source_table=TABLE_FCST_VAREPS)
        if not ok:
            st.info(
                "Extended-range (ECMWF-vareps) maps are unavailable — the "
                "`temperature_forecast_vareps` sandbox table has not been populated yet."
            )


# ─── Hydro: Three Gorges ─────────────────────────────────────────────────────────
def load_three_gorges_precip_frame() -> pd.DataFrame:
    """Three Gorges catchment rainfall in the dashboard's shared watershed shape:
    delivery_date, source ('actual'/'forecast'), precip_mm, precip_clim_mm,
    precip_clim_std_mm — so the Hydro pages can all use one chart block."""
    hist, fcst, clim = load_watershed_precip('Three Gorges')
    cols = ['delivery_date', 'source', 'precip_mm', 'precip_clim_mm', 'precip_clim_std_mm']
    frames = []
    last_actual = hist['date'].max() if not hist.empty else None
    for df, source in ((hist, 'actual'), (fcst, 'forecast')):
        if df.empty:
            continue
        d = df.rename(columns={'date': 'delivery_date', 'precipitation': 'precip_mm'}).copy()
        if source == 'forecast' and last_actual is not None:
            d = d[d['delivery_date'] > last_actual]
        d['source'] = source
        d['doy'] = d['delivery_date'].dt.day_of_year
        if not clim.empty:
            d = d.merge(clim.rename(columns={'mean_precip': 'precip_clim_mm',
                                             'std_precip': 'precip_clim_std_mm'}), on='doy', how='left')
        else:
            d['precip_clim_mm'] = np.nan
            d['precip_clim_std_mm'] = np.nan
        frames.append(d[cols])
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True).sort_values('delivery_date').reset_index(drop=True)


def render_three_gorges_maps():
    """15-day precipitation-deviation maps with the catchment outlined (on demand)."""
    with st.spinner("Loading catchment maps…"):
        ok = render_tile_row('East Asia', 'Precipitation', _near_term_periods(), overlay_three_gorges=True)
    if not ok:
        st.warning("No precipitation forecast grid available.")


# ─── Hurricanes: global view ─────────────────────────────────────────────────────
_HURRICANE_COLORS = {
    'TD':    '#9ca3af',
    'TS':    '#16a34a',
    'Cat 1': '#eab308',
    'Cat 2': '#f97316',
    'Cat 3': '#ef4444',
    'Cat 4': '#b91c1c',
    'Cat 5': '#7c3aed',
}

_BASIN_LABELS = {
    'Atlantic':     'ATL',
    'E.Pacific':    'EP',
    'W.Pacific':    'WP',
    'Indian Ocean': 'IO',
    'S.Pacific':    'SP',
}


def render_global_hurricanes():
    st.caption("Active tropical cyclones · NHC (Atlantic / E.Pacific) + JTWC via NOAA tgftp (W.Pacific / Indian Ocean / S.Pacific) · ECMWF AIFS if eccodes installed")

    with st.spinner("Fetching live hurricane data…"):
        try:
            result = load_hurricane_data()
            storms, sources = result if isinstance(result, tuple) else (result, {})
        except Exception as e:
            st.error(f"Hurricane data unavailable: {e}")
            return

    # ── Data source status ────────────────────────────────────────────────────
    src_parts = []
    has_errors = False
    for src, status in sources.items():
        if status in ('ok', 'skipped') or status.startswith('ok'):
            src_parts.append(f"**{src.upper()}** ✓")
        else:
            src_parts.append(f"**{src.upper()}** ✗")
            has_errors = True
    if src_parts:
        st.caption("Sources: " + "  ·  ".join(src_parts))

    if has_errors or not storms:
        with st.expander("Data source diagnostics", expanded=not storms):
            for src, status in sources.items():
                if status not in ('ok', 'skipped') and not status.startswith('ok'):
                    st.error(f"**{src.upper()}**: {status}")
                else:
                    st.success(f"**{src.upper()}**: {status}")
            st.write(f"Total storms loaded: **{len(storms)}**")

    # ── Map (always shown, even with no active storms) ────────────────────────
    fig = go.Figure()

    if storms:
        for storm in storms:
            color = _HURRICANE_COLORS.get(storm['category'], '#6b7280')

            # Forecast track — dashed line + small dots
            track = storm.get('forecast_track', [])
            if track:
                track_lons = [storm['lon']] + [p['lon'] for p in track]
                track_lats = [storm['lat']] + [p['lat'] for p in track]
                track_winds = [storm['wind_kt']] + [p['wind_kt'] for p in track]
                track_hrs   = ['Now'] + [f"+{p['hours']}h" for p in track]
                fig.add_trace(go.Scattergeo(
                    lon=track_lons, lat=track_lats,
                    mode='lines+markers',
                    line=dict(color=color, width=1.5, dash='dot'),
                    marker=dict(
                        size=[12] + [6] * len(track),
                        color=[_HURRICANE_COLORS.get(_kt_to_category_display(w), color)
                               for w in track_winds],
                        opacity=0.75,
                    ),
                    text=track_hrs,
                    hovertemplate='%{text}<br>%{lat:.1f}°N %{lon:.1f}°E<extra></extra>',
                    showlegend=False,
                ))

            # Current position — large marker with name label
            wind = storm['wind_kt']
            size = max(14, min(28, 10 + wind // 5))
            fig.add_trace(go.Scattergeo(
                lon=[storm['lon']], lat=[storm['lat']],
                mode='markers+text',
                marker=dict(
                    size=size, color=color,
                    symbol='circle',
                    line=dict(width=2, color='#0f172a'),
                ),
                text=[storm['name']],
                textposition='top center',
                textfont=dict(size=10, color='#0f172a', family='Inter, sans-serif'),
                name=f"{storm['name']}  {storm['category']}  {wind} kt  [{_BASIN_LABELS.get(storm['basin'], storm['basin'])}]",
                hovertemplate=(
                    f"<b>{storm['name']}</b>  ({storm['classification']})<br>"
                    f"Basin: {storm['basin']}<br>"
                    f"Category: {storm['category']}<br>"
                    f"Wind: {wind} kt<br>"
                    f"Pressure: {storm.get('pressure_mb', 'N/A')} mb<br>"
                    f"Last update: {storm.get('last_update', 'N/A')}<extra></extra>"
                ),
            ))

    fig.update_layout(
        geo=dict(
            projection_type='natural earth',
            showland=True,        landcolor='#e2e8f0',
            showocean=True,       oceancolor='#dbeafe',
            showcountries=True,   countrycolor='#94a3b8',
            showcoastlines=True,  coastlinecolor='#475569',
            showlakes=False,
            resolution=50,
            showframe=False,
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        height=520,
        margin=dict(l=0, r=0, t=0, b=0),
        font=dict(family='Inter, sans-serif', color='#0f172a', size=11),
        legend=dict(
            bgcolor='rgba(255,255,255,0.92)',
            font=dict(size=10, color='#374151'),
            bordercolor='#e2e8f0',
            borderwidth=1,
            x=0.01, y=0.01, xanchor='left', yanchor='bottom',
        ),
    )
    st.plotly_chart(fig, use_container_width=True)

    if not storms:
        st.info("No active tropical cyclones reported at this time.")
        return

    # ── Category legend ───────────────────────────────────────────────────────
    cat_cols = st.columns(7)
    for i, (cat, col) in enumerate(_HURRICANE_COLORS.items()):
        with cat_cols[i]:
            st.markdown(
                f'<div style="background:{col};color:#fff;border-radius:6px;'
                f'padding:4px 8px;text-align:center;font-size:0.75rem;'
                f'font-weight:600;font-family:Inter,sans-serif">{cat}</div>',
                unsafe_allow_html=True,
            )

    # ── Details table ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### ACTIVE STORMS")
    rows = []
    for s in storms:
        rows.append({
            'Name':          s['name'],
            'Basin':         s['basin'],
            'Category':      s['category'],
            'Wind (kt)':     s['wind_kt'],
            'Pressure (mb)': s.get('pressure_mb', 'N/A'),
            'Lat':           f"{s['lat']:.1f}°{'N' if s['lat'] >= 0 else 'S'}",
            'Lon':           f"{abs(s['lon']):.1f}°{'E' if s['lon'] >= 0 else 'W'}",
            'Forecast pts':  len(s.get('forecast_track', [])),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _kt_to_category_display(wind_kt: int) -> str:
    """Re-export for use inside render_hurricanes (avoid circular issue)."""
    if wind_kt < 34:    return 'TD'
    elif wind_kt < 64:  return 'TS'
    elif wind_kt < 83:  return 'Cat 1'
    elif wind_kt < 96:  return 'Cat 2'
    elif wind_kt < 113: return 'Cat 3'
    elif wind_kt < 137: return 'Cat 4'
    else:               return 'Cat 5'


# ─── Coal brief ──────────────────────────────────────────────────────────────────
_BRIEF_CSS = """
<style>
.brief-box {
    background: #f8fafc;
    border: 1px solid rgba(15,23,42,0.10);
    border-left: 3px solid #1d4ed8;
    border-radius: 10px;
    padding: 18px 22px;
    margin: 8px 0 16px;
}
.brief-bullet {
    padding: 6px 0;
    font-size: 0.91rem;
    color: #0f172a;
    line-height: 1.55;
    border-bottom: 1px solid rgba(15,23,42,0.06);
}
.brief-bullet:last-child { border-bottom: none; }
.brief-bullet b { color: #1d4ed8; }
</style>
"""


def _compute_cdd_summary(regions: list) -> dict:
    """CDD deviation summary per region: current (last 14d) and 14-day forecast,
    each vs the 2000-2024 normal AND the trailing 5-year average.

    Returns {region: {current_14d, anomaly, anomaly_5yr,
                      fcst_14d, fcst_anomaly, fcst_anomaly_5yr}} where
    "anomaly*" = vs 2000-24 normal and "*_5yr" = vs trailing 5-year average.

    The current deviation is the "already priced" read; the forecast deviation is
    the forward-risk read the AI brief is asked to weight most heavily.
    """
    today = pd.Timestamp.today().normalize()
    win = pd.Timedelta(days=14)
    summary = {}

    # Every region's current-season load is its own statement pair: run them together.
    prefetch(load_precomputed_historical,
             *[partial(load_current_year_cdd, r, mode='cdd') for r in regions])

    # Load all historical CDD once — filters per-region inside the loop
    try:
        precomp_hist = load_precomputed_historical()
    except Exception:
        precomp_hist = pd.DataFrame()

    def _clim_sum(clim_df, doys):
        """Sum of day-of-year mean CDD over the given day-of-year values."""
        if clim_df.empty or len(doys) == 0:
            return 0.0
        sub = clim_df[clim_df["day_of_year"].isin(list(doys))]
        return float(sub["mean_cdd"].sum())

    for region in regions:
        try:
            # ── Current-year CDD: ERA5 actuals + ECMWF-ENS forecast gap-fill ─────
            current_df = load_current_year_cdd(region, mode='cdd')
            if current_df.empty:
                continue
            current_df = current_df.copy()
            current_df["date"] = pd.to_datetime(current_df["date"])

            # ── Daily CDD climatologies: full normal + trailing 5-year ──────────
            region_hist = pd.DataFrame(columns=["date", "cdd"])
            if not precomp_hist.empty and "region" in precomp_hist.columns:
                region_hist = precomp_hist[precomp_hist["region"] == region][["date", "cdd"]].copy()
            clim_norm = compute_daily_cdd_climatology_v2(region_hist)
            clim_5yr = compute_daily_cdd_five_year_avg(region_hist)

            # Current window (last 14d up to today) — "already priced"
            recent = current_df[(current_df["date"] > today - win) & (current_df["date"] <= today)]
            # Forward window (next 14d) — "forward risk"
            fwd = current_df[(current_df["date"] > today) & (current_df["date"] <= today + win)]
            if recent.empty and fwd.empty:
                continue

            cur_sum = float(recent["cdd"].sum())
            cur_doys = recent["date"].dt.day_of_year.values
            fwd_sum = float(fwd["cdd"].sum())
            fwd_doys = fwd["date"].dt.day_of_year.values

            summary[region] = {
                "current_14d":      round(cur_sum, 1),
                "anomaly":          round(cur_sum - _clim_sum(clim_norm, cur_doys), 1),
                "anomaly_5yr":      round(cur_sum - _clim_sum(clim_5yr, cur_doys), 1),
                "fcst_14d":         round(fwd_sum, 1),
                "fcst_anomaly":     round(fwd_sum - _clim_sum(clim_norm, fwd_doys), 1),
                "fcst_anomaly_5yr": round(fwd_sum - _clim_sum(clim_5yr, fwd_doys), 1),
            }
        except Exception:
            continue

    return summary


_SIG_COLOR = {"BULLISH": "#16a34a", "BEARISH": "#dc2626", "NEUTRAL": "#6b7280"}
_SIG_ARROW = {"BULLISH": "▲", "BEARISH": "▼", "NEUTRAL": "●"}

_AGENT_META = [
    ("hurricane",   "🌀 Hurricanes",   "Supply chain risk"),
    ("kaub",        "🌊 Rhine / Kaub",  "Inland transport"),
    ("cdd_eu",      "🌡 EU CDD",        "Gas-coal switching"),
    ("cdd_asia",    "🌡 China + Asia CDD", "Coal power demand"),
    ("china_hydro", "💧 China Hydro",   "Three Gorges"),
]


def _avg_field(summary: dict, key: str) -> float:
    """Mean of `key` across a CDD summary dict (0.0 if empty)."""
    vals = [d.get(key, 0.0) for d in summary.values()]
    return sum(vals) / len(vals) if vals else 0.0


def _render_market_indexes(kaub_cm, cdd_eu_summary, cdd_china_summary, cdd_asia_summary):
    """Pre-loaded KPI cards: Kaub level + EU / China / Asia CDD.

    Each CDD card shows the current anomaly vs normal (headline) with a sub-line
    giving the deviation vs the trailing 5-yr average and the 14-day forecast.
    """
    cards = []  # (label, value, colour, status, subline)

    # Kaub Rhine level
    if kaub_cm is not None:
        if kaub_cm >= 200:
            k_col, k_status = "#16a34a", "NORMAL"
        elif kaub_cm >= 130:
            k_col, k_status = "#d97706", "CONSTRAINED"
        elif kaub_cm >= 78:
            k_col, k_status = "#dc2626", "RESTRICTED"
        else:
            k_col, k_status = "#7f1d1d", "CRITICAL"
        cards.append(("Rhine / Kaub", f"{kaub_cm:.0f} cm", k_col, k_status, "barge transport"))
    else:
        cards.append(("Rhine / Kaub", "N/A", "#9ca3af", "unavailable", ""))

    def _cdd_card(label, summary, thr):
        cur = _avg_field(summary, "anomaly")
        a5 = _avg_field(summary, "anomaly_5yr")
        fc = _avg_field(summary, "fcst_anomaly")
        col = "#dc2626" if cur > thr else ("#2563eb" if cur < -thr else "#6b7280")
        status = "WARM" if cur > thr else ("COOL" if cur < -thr else "NEAR NORMAL")
        sub = f"vs 5-yr {a5:+.1f} · fcst {fc:+.1f}"
        return (label, f"{cur:+.1f} °C·d", col, status, sub)

    if cdd_eu_summary:
        cards.append(_cdd_card("EU CDD (vs normal)", cdd_eu_summary, 2.0))
    if cdd_china_summary:
        cards.append(_cdd_card("China CDD (vs normal)", cdd_china_summary, 3.0))
    if cdd_asia_summary:
        cards.append(_cdd_card("Asia CDD (vs normal)", cdd_asia_summary, 3.0))

    cols = st.columns(len(cards))
    for i, (label, value, val_col, status, sub) in enumerate(cards):
        sub_html = (f'<div style="font-size:0.62rem;color:#94a3b8;margin-top:3px">{sub}</div>'
                    if sub else "")
        with cols[i]:
            st.markdown(
                f'<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;'
                f'padding:14px 16px;text-align:center;min-height:104px">'
                f'<div style="font-size:0.66rem;color:#6b7280;font-weight:700;'
                f'text-transform:uppercase;letter-spacing:0.04em;margin-bottom:5px">{label}</div>'
                f'<div style="font-size:1.3rem;font-weight:800;color:{val_col};margin-bottom:3px">{value}</div>'
                f'<div style="font-size:0.7rem;color:{val_col};font-weight:700">{status}</div>'
                f'{sub_html}'
                f'</div>',
                unsafe_allow_html=True,
            )


def _render_agent_signal_cards(signals: dict, kaub_cm=None):
    """One KPI card per specialist agent + full-width overall signal card."""
    agents = list(_AGENT_META)
    # replace generic Kaub subtitle with live level if available
    if kaub_cm is not None:
        agents[1] = ("kaub", "🌊 Rhine / Kaub", f"{kaub_cm:.0f} cm")

    cols = st.columns(len(agents))
    for i, (key, label, subtitle) in enumerate(agents):
        sig = signals.get(key, "NEUTRAL")
        color = _SIG_COLOR.get(sig, "#6b7280")
        arrow = _SIG_ARROW.get(sig, "●")
        with cols[i]:
            st.markdown(
                f'<div style="background:#f8fafc;border:1px solid #e2e8f0;'
                f'border-top:4px solid {color};border-radius:10px;'
                f'padding:14px 16px;text-align:center">'
                f'<div style="font-size:0.68rem;color:#6b7280;font-weight:700;'
                f'text-transform:uppercase;letter-spacing:0.04em;margin-bottom:5px">{label}</div>'
                f'<div style="font-size:1.05rem;font-weight:800;color:{color};margin-bottom:4px">'
                f'{arrow} {sig}</div>'
                f'<div style="font-size:0.7rem;color:#94a3b8">{subtitle}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Overall signal — full-width coloured bar
    overall = signals.get("synthesis", "NEUTRAL")
    o_color = _SIG_COLOR.get(overall, "#6b7280")
    o_arrow = _SIG_ARROW.get(overall, "●")
    st.markdown(
        f'<div style="background:{o_color};border-radius:10px;'
        f'padding:12px 24px;text-align:center;margin-top:10px">'
        f'<span style="font-size:0.72rem;color:rgba(255,255,255,0.85);'
        f'font-weight:700;text-transform:uppercase;letter-spacing:0.07em">'
        f'OVERALL COAL MARKET SIGNAL&nbsp;&nbsp;</span>'
        f'<span style="font-size:1.25rem;font-weight:900;color:#ffffff">'
        f'{o_arrow} {overall}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_coal_brief(get_credentials, auto_generate: bool = False):
    """AI coal market brief. `get_credentials` returns (tenant, client, secret) for
    Azure OpenAI — injected by app.py so both desk briefs share one credential path.
    `auto_generate=True` runs the analysis straight away (sidebar button)."""
    st.markdown("#### AI COAL MARKET BRIEF")
    st.caption(
        "6-agent AI analysis: storm supply risk · Rhine/Kaub transport · "
        "European CDD · Asia-Pacific CDD · China Three Gorges hydro → coal market outlook"
    )
    st.markdown(_BRIEF_CSS, unsafe_allow_html=True)

    # ── Market Indicators (pre-loaded, always visible) ────────────────────────
    st.markdown(
        '<div style="font-size:0.75rem;font-weight:700;color:#374151;'
        'text-transform:uppercase;letter-spacing:0.05em;margin-bottom:8px">'
        'MARKET INDICATORS</div>',
        unsafe_allow_html=True,
    )
    with st.spinner("Loading indicators…"):
        prefetch(load_precomputed_historical,
                 *[partial(load_current_year_cdd, r, mode='cdd')
                   for r in EU_REGIONS + CHINA_REGIONS + ASIA_REGIONS])
        try:
            _, kaub_cm_pre = _fetch_kaub_level_cached()
        except Exception:
            kaub_cm_pre = None
        try:
            cdd_eu_pre = _compute_cdd_summary(EU_REGIONS)
        except Exception:
            cdd_eu_pre = {}
        try:
            cdd_china_pre = _compute_cdd_summary(CHINA_REGIONS)
        except Exception:
            cdd_china_pre = {}
        try:
            cdd_asia_pre = _compute_cdd_summary(ASIA_REGIONS)
        except Exception:
            cdd_asia_pre = {}
    _render_market_indexes(kaub_cm_pre, cdd_eu_pre, cdd_china_pre, cdd_asia_pre)

    st.markdown("---")

    # ── AI Agent Signals ──────────────────────────────────────────────────────
    tenant_id, client_id, client_secret = get_credentials()
    if not all([tenant_id, client_id, client_secret]):
        st.warning(
            "Azure OpenAI credentials not found. Configure AZURE_TENANT_ID / AZURE_CLIENT_ID / "
            "AZURE_CLIENT_SECRET (app.yaml secrets)."
        )
        return

    col_txt, col_btn = st.columns([5, 1])
    with col_btn:
        generate = st.button("Generate", type="primary", key="coal_brief_btn") or auto_generate

    cached = st.session_state.get("coal_brief_result")

    if not generate and not cached:
        st.info(
            "Click **Generate** to run the 6-agent AI analysis. "
            "Each run makes 6 Azure OpenAI calls (~20-30 seconds)."
        )
        with st.expander("What each agent uses"):
            st.markdown("""
| Agent | Data source |
|---|---|
| Hurricane | NHC + JTWC live storm data (already loaded by this app) |
| Kaub | Live Rhine gauge from Pegelonline (German Federal Waterways) |
| European CDD | Germany, France — current & 14-day forecast vs normal **and** 5-yr avg |
| China + Asia CDD | China N/C/S (own block) + Japan, S. Korea, India — vs normal **and** 5-yr avg |
| China hydro | Three Gorges catchment precipitation from Databricks ERA5/ECMWF |
| Synthesis | Combines all five findings into 5-6 coal trader bullets |
""")
        return

    if generate:
        progress = st.empty()

        def _prog(msg: str):
            progress.caption(f"⟳  {msg}")

        try:
            _prog("Loading storm data…")
            storms_result = load_hurricane_data()
            storms, _ = storms_result if isinstance(storms_result, tuple) else (storms_result, {})

            _prog("Computing European CDD anomalies…")
            cdd_eu = {}
            try:
                cdd_eu = _compute_cdd_summary(EU_REGIONS)
            except Exception:
                pass

            _prog("Computing China CDD anomalies…")
            cdd_china = {}
            try:
                cdd_china = _compute_cdd_summary(CHINA_REGIONS)
            except Exception:
                pass

            _prog("Computing Asia-Pacific CDD anomalies…")
            cdd_asia = {}
            try:
                cdd_asia = _compute_cdd_summary(ASIA_REGIONS)
            except Exception:
                pass

            _prog("Loading Three Gorges watershed precipitation…")
            tg_hist, tg_fcst, tg_clim = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            try:
                tg_hist, tg_fcst, tg_clim = load_watershed_precip("Three Gorges")
            except Exception:
                pass

            result = generate_coal_brief(
                storms=storms,
                three_gorges_hist=tg_hist,
                three_gorges_fcst=tg_fcst,
                three_gorges_clim=tg_clim,
                cdd_eu=cdd_eu,
                cdd_asia=cdd_asia,
                cdd_china=cdd_china,
                azure_tenant_id=tenant_id,
                azure_client_id=client_id,
                azure_client_secret=client_secret,
                progress_cb=_prog,
            )
            st.session_state["coal_brief_result"] = result
            cached = result

        except Exception as exc:
            progress.empty()
            st.error(f"Brief generation failed: {exc}")
            with st.expander("Error details"):
                import traceback
                st.code(traceback.format_exc())
            return

        progress.empty()

    if not cached:
        return

    # ── Agent signal cards ────────────────────────────────────────────────────
    st.markdown(
        '<div style="font-size:0.75rem;font-weight:700;color:#374151;'
        'text-transform:uppercase;letter-spacing:0.05em;margin:12px 0 8px">'
        'AGENT SIGNALS</div>',
        unsafe_allow_html=True,
    )
    _render_agent_signal_cards(
        cached.get("signals", {}),
        kaub_cm=cached.get("kaub_level_cm"),
    )

    st.markdown("---")

    # ── Synthesis brief ───────────────────────────────────────────────────────
    kaub_str = (f" · Kaub {cached['kaub_level_cm']:.0f} cm"
                if cached.get("kaub_level_cm") else "")
    st.markdown(f"**Coal Market Brief**{kaub_str} · {cached['generated_at']}")

    st.markdown(
        f'<div class="brief-box">{brief_to_html_bullets(cached["synthesis"])}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("#### SPECIALIST AGENT OUTPUTS")
    c1, c2 = st.columns(2)
    with c1:
        with st.expander("Hurricane / storm supply risk"):
            st.markdown(cached["hurricane"])
        with st.expander("European CDD / gas-coal switching"):
            st.markdown(cached.get("cdd_eu", ""))
        with st.expander("China Three Gorges hydro"):
            st.markdown(cached["china_hydro"])
    with c2:
        kaub_exp = (f"Rhine / Kaub — {cached['kaub_level_cm']:.0f} cm"
                    if cached.get("kaub_level_cm") else "Rhine / Kaub")
        with st.expander(kaub_exp):
            st.markdown(cached["kaub"])
        with st.expander("Asia-Pacific CDD / coal power demand"):
            st.markdown(cached.get("cdd_asia", ""))


# ─── Kaub (Rhine) ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_kaub_level_cached() -> tuple[list, float | None]:
    """Cached Kaub level fetch — refreshes every hour."""
    return fetch_kaub_levels()


@st.cache_data(ttl=21600, show_spinner=False)
def _fetch_kaub_pdf() -> bytes:
    import requests as _req
    r = _req.get(
        "https://vorhersage.bafg.de/14-Tage-Vorhersage/Kaub_14Tage.pdf",
        headers={"User-Agent": "Mozilla/5.0 (compatible; CDD-Dashboard/1.0)"},
        timeout=30,
    )
    r.raise_for_status()
    return r.content


def render_kaub_levels():
    st.markdown("#### KAUB — RHINE WATER LEVEL FORECAST")
    st.caption(
        "14-day water level forecast at the Kaub gauge (Rhine km 546) · "
        "Source: BfG — German Federal Institute of Hydrology"
    )
    with st.spinner("Loading Kaub forecast…"):
        try:
            pdf_bytes = _fetch_kaub_pdf()
        except Exception as e:
            st.error(f"Could not load Kaub forecast: {e}")
            st.markdown(
                "[Open Kaub 14-day forecast PDF directly ↗](https://vorhersage.bafg.de/14-Tage-Vorhersage/Kaub_14Tage.pdf)"
            )
            return

    import base64 as _b64
    b64 = _b64.b64encode(pdf_bytes).decode()
    st.markdown(
        f'<iframe src="data:application/pdf;base64,{b64}" '
        f'width="100%" height="880" style="border:none;border-radius:8px;" '
        f'type="application/pdf"></iframe>',
        unsafe_allow_html=True,
    )
    st.download_button(
        label="Download PDF",
        data=pdf_bytes,
        file_name="Kaub_14Tage.pdf",
        mime="application/pdf",
    )
