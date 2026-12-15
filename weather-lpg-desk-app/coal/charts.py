"""Plotly chart builders — Coal Desk CDD Dashboard."""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from .style import PLOTLY_LAYOUT
from _season_chart import make_season_chart
from .config import HIST_START_YEAR, HIST_END_YEAR, FIVE_YEAR_START, BASE_TEMP, region_mode, season_bounds, season_label

# Colors for the 5 most-similar historical years — saturated for white background
_SIMILAR_COLORS = ['#1d4ed8', '#7c3aed', '#ea580c', '#0369a1', '#16a34a']

# Per-model colours and legend labels for the CDD Forecast tab
_MODEL_COLORS = {'ecmwf-ens': '#ea580c', 'ecmwf-vareps': '#7c3aed'}
_MODEL_LABELS = {'ecmwf-ens': 'ENS (14d)', 'ecmwf-vareps': 'vareps (44d)'}


def _apply_theme(fig: go.Figure) -> go.Figure:
    """Apply the shared dark-navy Plotly theme."""
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


# ─── Cumulative CDD chart ────────────────────────────────────────────────────────

def make_cumulative_cdd_chart(
    region: str,
    cum_current: pd.DataFrame,
    cum_prev: pd.DataFrame,
    normal: pd.DataFrame,
    current_year: int,
    all_historical_cumulative: dict = None,
    similar_years: list = None,
    ensemble_spread: pd.DataFrame = None,
    five_year_avg: pd.DataFrame = None,
) -> go.Figure:
    """Cumulative degree-day chart (CDD or HDD, per region_mode) for one coal region.

    Adapts the coal pipeline's frames to the dashboard's shared season chart
    (_season_chart.make_season_chart), which carries this chart's design.

    Args:
        current_year: calendar year in which the current season started.
        all_historical_cumulative: dict {year: cum_df} for every historical season.
        similar_years: list of (year, score) from compute_similar_years(), best first.
        five_year_avg: cumulative 5-year average (day_of_season, mean).
    """
    mode = region_mode(region).upper()
    start, end = season_bounds(region, current_year)

    def _values(df):
        return df.rename(columns={'cumulative_cdd': 'value'}) if df is not None else None

    history = {
        season_label(region, year): _values(cum_df)
        for year, cum_df in sorted((all_historical_cumulative or {}).items())
        if year != current_year and not cum_df.empty
    }
    similar = [(season_label(region, year), score) for year, score in (similar_years or [])]

    current = _values(cum_current)
    today = pd.Timestamp.today().normalize()
    actual = current[current['date'] <= today] if not current.empty else current
    forecast = current[current['date'] > today] if not current.empty else current

    spread = None
    if ensemble_spread is not None and not ensemble_spread.empty:
        spread = ensemble_spread.rename(columns={'cumulative_lower': 'lower', 'cumulative_upper': 'upper'})

    return make_season_chart(
        title=f"Cumulative {mode} — {region}",
        unit_label=f"Cumulative {mode} (°C·d)",
        x_title=f"Days since {start.day} {start:%B}",
        season_days=(end - start).days + 1,
        current_label=season_label(region, current_year),
        actual=actual, forecast=forecast,
        history=history, similar=similar,
        normal=normal, normal_label=f"Normal {HIST_START_YEAR}–{HIST_END_YEAR}",
        five_year_avg=five_year_avg, five_year_label=f"5-yr avg {FIVE_YEAR_START}–{HIST_END_YEAR}",
        previous=_values(cum_prev), previous_label=season_label(region, current_year - 1),
        spread=spread,
        season_start=start,
    )


# ─── Temperature time series ────────────────────────────────────────────────────

def make_temperature_chart(city: str, city_data: pd.DataFrame) -> go.Figure:
    """Daily temperature time series with forecast extension."""
    fig = go.Figure()
    today = pd.Timestamp.today().normalize()
    hist = city_data[city_data['date'] <= today]
    fcst = city_data[city_data['date'] > today]

    if not hist.empty:
        fig.add_trace(go.Scatter(
            x=hist['date'], y=hist['temperature'],
            mode='lines', name='Observed',
            line=dict(color='#1d4ed8', width=1.5),
        ))
    if not fcst.empty:
        connect = pd.concat([hist.tail(1), fcst]) if not hist.empty else fcst
        fig.add_trace(go.Scatter(
            x=connect['date'], y=connect['temperature'],
            mode='lines', name='Forecast (ENS)',
            line=dict(color='#ea580c', width=2, dash='dash'),
        ))

    fig.add_hline(y=BASE_TEMP, line_dash='dot', line_color='#16a34a',
                  annotation_text=f"CDD base ({BASE_TEMP}°C)",
                  annotation_font_color='#16a34a')

    fig.update_layout(
        title=dict(text=f"Daily Mean Temperature — {city}", font=dict(size=14)),
        xaxis_title="Date", yaxis_title="°C",
        height=340,
    )
    return _apply_theme(fig)


# ─── Daily CDD bar chart ─────────────────────────────────────────────────────────

def make_daily_cdd_bars(city: str, city_data: pd.DataFrame) -> go.Figure:
    """Bar chart of daily CDD (last 30 days + forecast)."""
    fig = go.Figure()
    today = pd.Timestamp.today().normalize()
    df = city_data.copy()
    df['cdd'] = (df['temperature'] - BASE_TEMP).clip(lower=0)
    recent = df[df['date'] >= today - timedelta(days=30)]

    hist_r = recent[recent['date'] <= today]
    fcst_r = recent[recent['date'] > today]

    if not hist_r.empty:
        fig.add_trace(go.Bar(
            x=hist_r['date'], y=hist_r['cdd'],
            name='Actual', marker_color='#1d4ed8',
            marker_line_width=0,
        ))
    if not fcst_r.empty:
        fig.add_trace(go.Bar(
            x=fcst_r['date'], y=fcst_r['cdd'],
            name='Forecast', marker_color='#ea580c',
            marker_line_width=0,
        ))

    fig.update_layout(
        title=dict(text=f"Daily CDD — {city}", font=dict(size=14)),
        xaxis_title="Date", yaxis_title="CDD (°C·d)",
        height=280, barmode='stack',
    )
    return _apply_theme(fig)


# ─── CDD Forecast charts ─────────────────────────────────────────────────────────

def make_forecast_temperature_chart(region: str, fcst_temp: pd.DataFrame, clim_temp: pd.DataFrame) -> go.Figure:
    """Forecast temperature vs climatological normal. Handles multi-model data (model column optional)."""
    fig = go.Figure()

    if not fcst_temp.empty:
        # Build climatology band over the full date range across all models
        all_dates = fcst_temp[['date']].drop_duplicates().sort_values('date').copy()
        all_dates['day_of_year'] = pd.to_datetime(all_dates['date']).dt.day_of_year

        if not clim_temp.empty:
            cband = all_dates.merge(clim_temp, on='day_of_year', how='left').sort_values('date')
            fig.add_trace(go.Scatter(
                x=cband['date'], y=cband['mean_temp'] + cband['std_temp'],
                mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip',
            ))
            fig.add_trace(go.Scatter(
                x=cband['date'], y=cband['mean_temp'] - cband['std_temp'],
                mode='lines', line=dict(width=0),
                fill='tonexty', fillcolor='rgba(107,114,128,0.15)',
                name='Clim ±1σ',
            ))
            fig.add_trace(go.Scatter(
                x=cband['date'], y=cband['mean_temp'],
                mode='lines', line=dict(color='#9ca3af', dash='dash', width=1.5),
                name='Clim mean',
            ))

        if 'model' in fcst_temp.columns:
            for model in ['ecmwf-ens', 'ecmwf-vareps']:
                mdf = fcst_temp[fcst_temp['model'] == model].sort_values('date')
                if mdf.empty:
                    continue
                fig.add_trace(go.Scatter(
                    x=mdf['date'], y=mdf['temperature'],
                    mode='lines', name=_MODEL_LABELS.get(model, model),
                    line=dict(color=_MODEL_COLORS.get(model, '#ea580c'), width=2.5,
                              dash='solid' if model == 'ecmwf-ens' else 'dash'),
                ))
        else:
            fig.add_trace(go.Scatter(
                x=fcst_temp['date'], y=fcst_temp['temperature'],
                mode='lines', name='Forecast',
                line=dict(color='#ea580c', width=2.5),
            ))

    fig.add_hline(y=BASE_TEMP, line_dash='dot', line_color='#16a34a',
                  annotation_text=f"{region_mode(region).upper()} base ({BASE_TEMP}°C)",
                  annotation_font_color='#16a34a')

    fig.update_layout(
        title=dict(text=f"Temperature Forecast — {region}", font=dict(size=13, color='#0f172a')),
        xaxis_title=None, yaxis_title="°C",
        height=310,
        margin=dict(l=50, r=120, t=40, b=35),
        legend=dict(x=1.01, y=1, xanchor='left', font=dict(size=10, color='#374151'),
                    bgcolor='rgba(255,255,255,0.92)', bordercolor='#e2e8f0', borderwidth=1),
    )
    return _apply_theme(fig)


def make_forecast_cdd_deviation_chart(region: str, fcst_cdd: pd.DataFrame, clim_cdd: pd.DataFrame) -> go.Figure:
    """Daily degree-day (CDD or HDD per region_mode) deviation from normal (forecast − climatology).
    Handles multi-model data."""
    fig = go.Figure()

    if not fcst_cdd.empty and not clim_cdd.empty:
        if 'model' in fcst_cdd.columns:
            for model in ['ecmwf-ens', 'ecmwf-vareps']:
                mdf = fcst_cdd[fcst_cdd['model'] == model].copy().sort_values('date')
                if mdf.empty:
                    continue
                mdf['day_of_year'] = pd.to_datetime(mdf['date']).dt.day_of_year
                merged = mdf.merge(clim_cdd, on='day_of_year', how='left')
                merged['mean_cdd'] = merged['mean_cdd'].fillna(0)
                merged['deviation'] = merged['cdd'] - merged['mean_cdd']
                warm_col = _MODEL_COLORS.get(model, '#ea580c')
                cool_col = '#2563eb' if model == 'ecmwf-ens' else '#6d28d9'
                bar_colors = [warm_col if d >= 0 else cool_col for d in merged['deviation']]
                fig.add_trace(go.Bar(
                    x=merged['date'], y=merged['deviation'],
                    name=_MODEL_LABELS.get(model, model),
                    marker_color=bar_colors, marker_line_width=0,
                    opacity=0.85 if model == 'ecmwf-ens' else 0.45,
                ))
        else:
            df = fcst_cdd.copy()
            df['day_of_year'] = pd.to_datetime(df['date']).dt.day_of_year
            merged = df.merge(clim_cdd, on='day_of_year', how='left')
            merged['mean_cdd'] = merged['mean_cdd'].fillna(0)
            merged['deviation'] = merged['cdd'] - merged['mean_cdd']
            bar_colors = ['#dc2626' if d >= 0 else '#2563eb' for d in merged['deviation']]
            fig.add_trace(go.Bar(
                x=merged['date'], y=merged['deviation'],
                name='Deviation', marker_color=bar_colors, marker_line_width=0, opacity=0.85,
            ))
    elif not fcst_cdd.empty:
        src = fcst_cdd[fcst_cdd['model'] == 'ecmwf-ens'] if 'model' in fcst_cdd.columns else fcst_cdd
        fig.add_trace(go.Bar(x=src['date'], y=src['cdd'], name=region_mode(region).upper(), marker_color='#ea580c'))

    fig.add_hline(y=0, line_color='#94a3b8', line_width=1)

    fig.update_layout(
        title=dict(text=f"{region_mode(region).upper()} Anomaly vs Normal — {region}", font=dict(size=13, color='#0f172a')),
        xaxis_title=None, yaxis_title="°C·d deviation",
        height=250, barmode='overlay',
        margin=dict(l=50, r=120, t=40, b=35),
        legend=dict(x=1.01, y=1, xanchor='left', font=dict(size=10, color='#374151'),
                    bgcolor='rgba(255,255,255,0.92)', bordercolor='#e2e8f0', borderwidth=1),
    )
    return _apply_theme(fig)


# ─── Anomaly map ─────────────────────────────────────────────────────────────────

def make_anomaly_map(anomalies: pd.DataFrame, target_date) -> go.Figure:
    """Scatter-geo map color-coded by temperature anomaly."""
    fig = px.scatter_geo(
        anomalies,
        lat='latitude', lon='longitude',
        color='anomaly',
        hover_name='city',
        hover_data={'temperature': ':.1f', 'climatology': ':.1f', 'anomaly': ':.1f'},
        color_continuous_scale='RdBu_r',
        color_continuous_midpoint=0,
        range_color=[-8, 8],
        size_max=12,
        title=f"Temperature Anomaly (°C) — {target_date}",
        projection='natural earth',
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=0.6, color='#ffffff')))
    fig.update_layout(
        height=550,
        margin=dict(l=0, r=0, t=50, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='#ffffff',
        font=dict(family='Inter, sans-serif', color='#0f172a'),
        geo=dict(
            bgcolor='#dbeafe',
            landcolor='#e2e8f0',
            showland=True,
            showcountries=True,
            countrycolor='#94a3b8',
            coastlinecolor='#475569',
            showocean=True,
            oceancolor='#dbeafe',
            showlakes=False,
        ),
    )
    return fig
