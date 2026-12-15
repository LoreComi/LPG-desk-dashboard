"""Coal-desk chart chrome.

Kept separate from the dashboard-wide _style.PLOTLY_LAYOUT on purpose: the coal
degree-day charts (China and the other coal regions) keep the coal desk's own look.
Page chrome (CSS, KPI cards, nav) comes from the shared _style module.
"""

# Plotly light theme — white plot area, slate text, subtle grid
PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='#ffffff',
    font=dict(family='Inter, sans-serif', color='#0f172a', size=12),
    xaxis=dict(
        gridcolor='#e2e8f0',
        zerolinecolor='#cbd5e1',
        linecolor='#e2e8f0',
        tickfont=dict(color='#6b7280', size=11),
        title_font=dict(color='#374151'),
    ),
    yaxis=dict(
        gridcolor='#e2e8f0',
        zerolinecolor='#cbd5e1',
        linecolor='#e2e8f0',
        tickfont=dict(color='#6b7280', size=11),
        title_font=dict(color='#374151'),
    ),
    margin=dict(l=55, r=20, t=55, b=45),
    legend=dict(
        bgcolor='rgba(255,255,255,0.92)',
        font=dict(size=11, color='#374151'),
        bordercolor='#e2e8f0',
        borderwidth=1,
    ),
)
