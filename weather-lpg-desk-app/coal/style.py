"""Chart chrome for the coal-desk charts.

Same tokens as the rest of the dashboard (_style.py) — one typeface, one grid,
one ink scale — with the legend left at Plotly's default position (right of the
plot), which the coal charts are laid out for.
"""
from _style import SURFACE, INK_PRIMARY, INK_SECONDARY, INK_MUTED, GRIDLINE, BASELINE

PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor=SURFACE,
    font=dict(family='Inter, sans-serif', color=INK_PRIMARY, size=12),
    xaxis=dict(
        gridcolor=GRIDLINE, zerolinecolor=BASELINE, linecolor=GRIDLINE,
        tickfont=dict(color=INK_MUTED, size=11), title_font=dict(color=INK_SECONDARY),
    ),
    yaxis=dict(
        gridcolor=GRIDLINE, zerolinecolor=BASELINE, linecolor=GRIDLINE,
        tickfont=dict(color=INK_MUTED, size=11), title_font=dict(color=INK_SECONDARY),
    ),
    margin=dict(l=55, r=20, t=55, b=45),
    legend=dict(
        bgcolor='rgba(255,255,255,0.92)',
        font=dict(size=11, color=INK_SECONDARY),
        bordercolor=GRIDLINE,
        borderwidth=1,
    ),
)
