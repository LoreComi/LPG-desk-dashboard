"""Gridded anomaly maps (cartopy / matplotlib) — built to stay fast.

The coal app drew these straight into the page: every rerun re-ran up to 14
SQL statements one after another and re-rendered up to 7 cartopy figures, and
because the page lived in a tab it did so on *every* click anywhere in the app.

Three things make them cheap here:
  1. the page only runs when it is the selected sidebar page (see app.py);
  2. the per-period grids are fetched concurrently (load_tiles) instead of
     serially — wall time is one statement pair, not seven;
  3. each rendered map is cached as PNG bytes (tile_png), so a rerun — changing
     a widget, coming back to the page — re-uses the image instead of
     re-projecting coastlines and re-contouring.
"""
from __future__ import annotations

import base64
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import streamlit as st

from .data import (
    MAP_REGIONS, THREE_GORGES_DAM,
    load_gridded_anomalies_multiday, load_gridded_precip_deviation,
)

_MPL_STYLE = {
    'figure.facecolor': '#ffffff',
    'axes.facecolor':   '#ffffff',
    'text.color':       '#0f172a',
    'axes.labelcolor':  '#374151',
    'xtick.color':      '#6b7280',
    'ytick.color':      '#6b7280',
    'axes.titlecolor':  '#0f172a',
    'axes.edgecolor':   '#e2e8f0',
    'grid.color':       '#e2e8f0',
    'axes.titlesize':   13,
    'font.family':      'sans-serif',
}
_LAND_COLOR = '#e2e8f0'
_OCEAN_COLOR = '#dbeafe'
_COAST_COLOR = '#475569'
_BORDER_COLOR = '#94a3b8'

# variable -> (colormap, contour levels, colorbar label)
_VARIABLE_STYLE = {
    'Temperature':   ('RdBu_r', np.linspace(-10, 10, 21), 'T2m Anomaly (°C)'),
    'Precipitation': ('BrBG',   np.linspace(-8, 8, 17),   'Precip Deviation (mm/day)'),
}

_MAX_PARALLEL_QUERIES = 8


@lru_cache(maxsize=1)
def has_cartopy() -> bool:
    try:
        import cartopy.crs  # noqa: F401
        import cartopy.feature  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=4)
def _geojson_ring(filename: str, step: int):
    """Outer ring of the first GeoJSON feature, subsampled every `step` vertices."""
    path = os.path.join(os.path.dirname(__file__), filename)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            g = json.load(f)
        coords = g['features'][0]['geometry']['coordinates'][0]
        return [[c[0], c[1]] for c in coords[::step]]
    except Exception:
        return None


def _draw_three_gorges(ax, cartopy_on: bool) -> None:
    """Three Gorges catchment (black) + full Yangtze basin (dark blue) + the dam."""
    import matplotlib.patches as mpatches
    dam_lon, dam_lat = THREE_GORGES_DAM
    kw = {}
    if cartopy_on:
        import cartopy.crs as ccrs
        kw['transform'] = ccrs.PlateCarree()

    # 12 510 -> ~1 250 pts for the catchment, 17 264 -> ~1 150 pts for the Yangtze
    for ring, edge, lw, z in ((_geojson_ring('yangtze_basin_precise.geojson', 15), 'darkblue', 1.6, 4),
                              (_geojson_ring('three_gorges_catchment.geojson', 10), 'black', 1.8, 5)):
        if ring:
            ax.add_patch(mpatches.Polygon(ring, closed=True, linewidth=lw, edgecolor=edge,
                                          facecolor='none', linestyle='-', alpha=0.9, zorder=z, **kw))
    ax.plot(dam_lon, dam_lat, marker='*', color='red', markersize=12, zorder=6, linestyle='None', **kw)
    ax.text(dam_lon + 0.4, dam_lat + 0.6, 'Three Gorges Dam', fontsize=6, fontweight='bold',
            color='red', zorder=6, **kw)


def _render_png(df: pd.DataFrame, bounds: dict, title: str, variable: str,
                overlay_three_gorges: bool, figsize=(5, 4), dpi: int = 110) -> bytes:
    """Contour one anomaly grid to PNG. Uses the object-oriented matplotlib API
    (no pyplot), so there is no global figure state to leak or close."""
    import matplotlib
    from matplotlib.figure import Figure

    cmap, levels, cbar_label = _VARIABLE_STYLE[variable]
    lats = np.sort(df['latitude'].unique())
    lons = np.sort(df['longitude'].unique())
    data_2d = (df.pivot_table(index='latitude', columns='longitude', values='anomaly')
                 .reindex(index=lats, columns=lons).values)
    cartopy_on = has_cartopy()

    with matplotlib.rc_context(_MPL_STYLE):
        fig = Figure(figsize=figsize)
        if cartopy_on:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.set_extent([bounds['lon_min'], bounds['lon_max'], bounds['lat_min'], bounds['lat_max']],
                          crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.OCEAN, color=_OCEAN_COLOR, zorder=0)
            ax.add_feature(cfeature.LAND, color=_LAND_COLOR, zorder=0)
            ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor=_BORDER_COLOR, zorder=2)
            ax.coastlines(linewidth=0.8, color=_COAST_COLOR, zorder=2)
            cf = ax.contourf(lons, lats, data_2d, levels=levels, cmap=cmap, extend='both',
                             transform=ccrs.PlateCarree(), zorder=1)
            gl = ax.gridlines(draw_labels=True, linewidth=0.4, color='#e2e8f0', alpha=0.9)
            gl.top_labels = False
            gl.right_labels = False
            gl.xlabel_style = {'color': '#6b7280', 'size': 7}
            gl.ylabel_style = {'color': '#6b7280', 'size': 7}
        else:
            ax = fig.add_subplot(1, 1, 1)
            cf = ax.contourf(lons, lats, data_2d, levels=levels, cmap=cmap, extend='both')
            ax.set_xlim(bounds['lon_min'], bounds['lon_max'])
            ax.set_ylim(bounds['lat_min'], bounds['lat_max'])
            ax.tick_params(labelsize=7)

        if overlay_three_gorges:
            _draw_three_gorges(ax, cartopy_on)

        cbar = fig.colorbar(cf, ax=ax, orientation='horizontal', pad=0.06, fraction=0.046, label=cbar_label)
        cbar.ax.xaxis.label.set_color('#374151')
        cbar.ax.tick_params(labelsize=7, colors='#6b7280')
        cbar.outline.set_edgecolor('#e2e8f0')
        ax.set_title(title, pad=8, fontsize=10)

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    return buf.getvalue()


@st.cache_data(ttl=1800, show_spinner=False, max_entries=96)
def tile_png(df: pd.DataFrame, map_region: str, variable: str, title: str,
             overlay_three_gorges: bool = False) -> bytes:
    """Rendered map for one period, cached as PNG bytes."""
    return _render_png(df, MAP_REGIONS[map_region], title, variable, overlay_three_gorges)


def _unwrapped(fn):
    """The plain function behind an st.cache_data wrapper (safe to call from worker threads)."""
    return getattr(fn, '__wrapped__', fn)


@st.cache_data(ttl=1800, show_spinner=False, max_entries=48)
def load_tiles(map_region: str, variable: str, periods: tuple, source_table: str | None = None) -> list:
    """Anomaly grids for several (start, end) periods, fetched concurrently.

    Returns one (DataFrame | None, error | None) pair per period, in order.
    """
    if variable == 'Temperature':
        fetch = _unwrapped(load_gridded_anomalies_multiday)
        kwargs = {'source_table': source_table} if source_table else {}
    else:
        fetch = _unwrapped(load_gridded_precip_deviation)
        kwargs = {}

    def _one(period):
        start, end = period
        try:
            return fetch(map_region, start, end, **kwargs), None
        except Exception as e:  # one failed period must not blank the others
            return None, str(e)

    with ThreadPoolExecutor(max_workers=min(_MAX_PARALLEL_QUERIES, max(1, len(periods)))) as pool:
        return list(pool.map(_one, periods))


def show_png(png: bytes) -> None:
    """Full-width image without depending on st.image's version-specific width arguments."""
    b64 = base64.b64encode(png).decode()
    st.markdown(f'<img src="data:image/png;base64,{b64}" style="width:100%;border-radius:8px;" />',
                unsafe_allow_html=True)


def render_tile_row(map_region: str, variable: str, labelled_periods: list, source_table: str | None = None,
                    overlay_three_gorges: bool = False) -> bool:
    """Draw one row of maps. labelled_periods: [(label, start, end), ...].

    Returns False if the source had no usable data for any period (e.g. the
    vareps table has not been populated), so the caller can show one note.
    """
    periods = tuple((s, e) for _, s, e in labelled_periods)
    results = load_tiles(map_region, variable, periods, source_table)
    if all(df is None for df, _ in results):
        return False
    cols = st.columns(len(labelled_periods))
    for col, (label, _, _), (df, err) in zip(cols, labelled_periods, results):
        with col:
            if err:
                st.error(err)
            elif df is None or df.empty:
                st.warning(f"{label}: no data")
            else:
                show_png(tile_png(df, map_region, variable, label, overlay_three_gorges))
    return True
