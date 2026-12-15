"""The dashboard's one cumulative-season chart.

Design taken from the coal desk's degree-day chart (every past season as faint
context, the most similar seasons picked out, normal band, 5-year average,
current season bold with its forecast and ensemble spread) and drawn with the
dashboard-wide tokens in _style.py — so US HDD, Asia HDD and the regional
degree-day pages all read the same way.

Colour is assigned by job, not by series order:
  context   every past season          one faint neutral
  reference normal / 5-yr avg / last   neutral inks, told apart by dash pattern
  identity  the most similar seasons   fixed categorical slots (rank 1 is always blue)
  emphasis  the current season         the one saturated, heavy line
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from _style import (
    PLOTLY_LAYOUT, INK_PRIMARY, INK_SECONDARY, INK_MUTED,
    CAT_BLUE, CAT_VIOLET, CAT_AQUA, CAT_YELLOW, CAT_MAGENTA, CAT_RED,
)

CURRENT_COLOR = CAT_RED
# Fixed slots for the 1st..5th most similar season — never cycled, never re-ordered.
SIMILAR_COLORS = [CAT_BLUE, CAT_VIOLET, CAT_AQUA, CAT_YELLOW, CAT_MAGENTA]
MAX_SIMILAR = len(SIMILAR_COLORS)


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def rank_similar_seasons(current: pd.DataFrame, history: dict, n: int = MAX_SIMILAR) -> list:
    """The n past seasons whose path so far best matches the current one.

    current: day_of_season, value (actuals only). history: {label: frame with
    day_of_season, value}. Score = 70% RMSE of the level + 30% RMSE of the
    day-to-day change, over the days elapsed so far. Returns [(label, score)],
    best first.
    """
    if current is None or current.empty or len(current) < 5 or not history:
        return []
    cur = current.sort_values("day_of_season")["value"].to_numpy(dtype=float)
    n_days = len(cur)
    scores = []
    for label, frame in history.items():
        if frame is None or len(frame) < n_days:
            continue
        past = frame.sort_values("day_of_season")["value"].to_numpy(dtype=float)[:n_days]
        rmse = float(np.sqrt(np.mean((cur - past) ** 2)))
        rate = float(np.sqrt(np.mean((np.diff(cur) - np.diff(past)) ** 2))) if n_days > 1 else 0.0
        scores.append((label, 0.7 * rmse + 0.3 * rate))
    scores.sort(key=lambda s: s[1])
    return scores[:n]


def make_season_chart(
    title: str,
    unit_label: str,
    x_title: str,
    season_days: int,
    current_label: str,
    actual: pd.DataFrame,
    forecast: pd.DataFrame | None = None,
    history: dict | None = None,
    similar: list | None = None,
    normal: pd.DataFrame | None = None,
    normal_label: str = "Normal",
    five_year_avg: pd.DataFrame | None = None,
    five_year_label: str = "5-yr avg",
    previous: pd.DataFrame | None = None,
    previous_label: str = "",
    spread: pd.DataFrame | None = None,
    season_start=None,
    height: int = 400,
) -> go.Figure:
    """Cumulative season chart. Every frame is indexed by `day_of_season` (1 = first day).

    actual / forecast / previous / history values: column `value`.
    normal: `mean`, optionally `upper` / `lower` for a ±1σ band.
    five_year_avg: `mean`.  spread: `lower` / `upper` (ensemble range on the forecast).
    similar: [(history label, score)] best first — see rank_similar_seasons().
    season_start: first calendar day of the current season. When given, every
    series (past seasons included) is drawn on the current season's calendar, so
    the axis and the hover read as dates instead of day numbers.
    """
    fig = go.Figure()
    history = history or {}
    similar = list(similar or [])[:MAX_SIMILAR]
    similar_labels = {label for label, _ in similar}
    hover = "%{y:,.0f}<extra>%{fullData.name}</extra>"
    start = pd.Timestamp(season_start) if season_start is not None else None

    def _x(frame):
        days = frame["day_of_season"]
        return days if start is None else start + pd.to_timedelta(days.astype(int) - 1, unit="D")

    # Context: every past season, faint, unlabelled.
    for label, frame in history.items():
        if label in similar_labels or frame is None or frame.empty:
            continue
        fig.add_trace(go.Scatter(
            x=_x(frame), y=frame["value"], mode="lines",
            line=dict(color=_rgba(INK_MUTED, 0.22), width=1),
            showlegend=False, hoverinfo="skip",
        ))

    # Reference: normal band + mean.
    if normal is not None and not normal.empty:
        if {"upper", "lower"}.issubset(normal.columns):
            fig.add_trace(go.Scatter(x=_x(normal), y=normal["upper"], mode="lines",
                                     line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=_x(normal), y=normal["lower"], mode="lines",
                                     line=dict(width=0), fill="tonexty",
                                     fillcolor=_rgba(INK_MUTED, 0.14),
                                     name=f"{normal_label} ±1σ", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=_x(normal), y=normal["mean"], mode="lines",
                                 line=dict(color=INK_MUTED, dash="dash", width=1.5),
                                 name=normal_label, hovertemplate=hover))

    if five_year_avg is not None and not five_year_avg.empty:
        fig.add_trace(go.Scatter(x=_x(five_year_avg), y=five_year_avg["mean"], mode="lines",
                                 line=dict(color=INK_SECONDARY, dash="dashdot", width=1.6),
                                 name=five_year_label, hovertemplate=hover))

    if previous is not None and not previous.empty and previous_label not in similar_labels:
        fig.add_trace(go.Scatter(x=_x(previous), y=previous["value"], mode="lines",
                                 line=dict(color=INK_SECONDARY, dash="dot", width=1.5),
                                 name=previous_label or "Previous season", hovertemplate=hover))

    # Identity: the most similar seasons, fixed colour per rank.
    for rank, (label, _score) in enumerate(similar):
        frame = history.get(label)
        if frame is None or frame.empty:
            continue
        fig.add_trace(go.Scatter(
            x=_x(frame), y=frame["value"], mode="lines",
            line=dict(color=SIMILAR_COLORS[rank], width=2, dash="dot"),
            name=f"{label}  (#{rank + 1} similar)", hovertemplate=hover,
        ))

    # Emphasis: the current season — ensemble range, forecast, then actuals on top.
    if spread is not None and not spread.empty:
        fig.add_trace(go.Scatter(x=_x(spread), y=spread["upper"], mode="lines",
                                 line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=_x(spread), y=spread["lower"], mode="lines",
                                 line=dict(width=0), fill="tonexty",
                                 fillcolor=_rgba(CURRENT_COLOR, 0.14),
                                 name="Forecast range (25–75th pct)", hoverinfo="skip"))

    has_actual = actual is not None and not actual.empty
    if forecast is not None and not forecast.empty:
        joined = pd.concat([actual.tail(1), forecast]) if has_actual else forecast
        fig.add_trace(go.Scatter(x=_x(joined), y=joined["value"], mode="lines",
                                 line=dict(color=CURRENT_COLOR, width=2, dash="dash"),
                                 name=f"{current_label} forecast", hovertemplate=hover))
    if has_actual:
        fig.add_trace(go.Scatter(x=_x(actual), y=actual["value"], mode="lines",
                                 line=dict(color=CURRENT_COLOR, width=3),
                                 name=f"{current_label} actual", hovertemplate=hover))

    fig.update_layout(**PLOTLY_LAYOUT)
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=INK_PRIMARY)),
        height=height,
        hovermode="x unified",
        margin=dict(l=55, r=20, t=50, b=45),
        legend=dict(orientation="v", x=1.01, y=1, xanchor="left", yanchor="top",
                    traceorder="reversed",   # current season first, context last
                    font=dict(size=10, color=INK_SECONDARY)),
    )
    if start is None:
        fig.update_xaxes(title_text=x_title, range=[0, season_days])
    else:
        fig.update_xaxes(title_text="", range=[f"{start:%Y-%m-%d}", f"{start + pd.Timedelta(days=season_days):%Y-%m-%d}"],
                         dtick="M1", tickformat="%b", hoverformat="%d %b")
    fig.update_yaxes(title_text=unit_label, rangemode="tozero")
    return fig
