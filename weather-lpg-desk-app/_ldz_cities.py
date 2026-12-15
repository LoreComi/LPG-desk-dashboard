"""City set for the v2 US gas-demand model: ERA5 / EC-ens grid points (0.5°) with
gas-demand weights.

hdd_w  ≈ state residential + commercial gas consumption (EIA, Bcf/yr, rounded; ~2022),
         split across the state's main metros. Drives the heating (HDD) index.
cdd_w  ≈ state share of gas-fired power generation (EIA, %, rounded). Drives the
         cooling (CDD) index — summer power burn.
Weights are approximate on purpose: the regression fits the overall sensitivity, the
weights only decide *where* in the country a degree of cold/heat matters most.
Coastal cities are snapped to an inland grid point so the 2 m temperature is over land.
"""
from __future__ import annotations

import pandas as pd

# (city, state, census_region, lat, lon, hdd_w, cdd_w)
CITIES = [
    ("New York",       "NY", "Northeast", 41.0,  -74.0,  600, 3.0),
    ("Syracuse",       "NY", "Northeast", 43.0,  -76.0,  150, 1.0),
    ("Newark/NJ",      "NJ", "Northeast", 40.5,  -74.5,  420, 2.5),
    ("Philadelphia",   "PA", "Northeast", 40.0,  -75.0,  250, 4.5),
    ("Pittsburgh",     "PA", "Northeast", 40.5,  -80.0,  160, 3.5),
    ("Boston",         "MA", "Northeast", 42.5,  -71.5,  240, 1.5),
    ("Hartford",       "CT", "Northeast", 42.0,  -72.5,  110, 1.5),
    ("Providence",     "RI", "Northeast", 42.0,  -71.5,   35, 0.5),
    ("Chicago",        "IL", "Midwest",   42.0,  -88.0,  560, 2.0),
    ("Springfield IL", "IL", "Midwest",   40.0,  -89.5,   90, 0.5),
    ("Detroit",        "MI", "Midwest",   42.5,  -83.5,  350, 1.5),
    ("Grand Rapids",   "MI", "Midwest",   43.0,  -85.5,  150, 1.0),
    ("Columbus",       "OH", "Midwest",   40.0,  -83.0,  200, 2.0),
    ("Cleveland",      "OH", "Midwest",   41.5,  -81.5,  250, 2.0),
    ("Milwaukee",      "WI", "Midwest",   43.0,  -88.0,  230, 1.0),
    ("Minneapolis",    "MN", "Midwest",   45.0,  -93.5,  250, 0.5),
    ("Indianapolis",   "IN", "Midwest",   40.0,  -86.0,  220, 1.5),
    ("St Louis",       "MO", "Midwest",   38.5,  -90.5,   90, 1.0),
    ("Kansas City",    "MO", "Midwest",   39.0,  -94.5,   70, 0.5),
    ("Des Moines",     "IA", "Midwest",   41.5,  -93.5,  130, 0.5),
    ("Omaha",          "NE", "Midwest",   41.5,  -96.0,   75, 0.3),
    ("Wichita",        "KS", "Midwest",   37.5,  -97.5,  105, 0.5),
    ("Houston",        "TX", "South",     30.0,  -95.5,  170, 10.0),
    ("Dallas",         "TX", "South",     33.0,  -97.0,  170, 7.0),
    ("Austin/SA",      "TX", "South",     30.0,  -98.0,   80, 4.0),
    ("Atlanta",        "GA", "South",     34.0,  -84.5,  190, 4.0),
    ("Baltimore",      "MD", "South",     39.5,  -76.5,  155, 1.0),
    ("Richmond",       "VA", "South",     37.5,  -77.5,  160, 3.0),
    ("Nashville",      "TN", "South",     36.0,  -87.0,  130, 1.5),
    ("Louisville",     "KY", "South",     38.0,  -85.5,   90, 1.0),
    ("Charlotte",      "NC", "South",     35.0,  -81.0,  140, 4.0),
    ("Columbia SC",    "SC", "South",     34.0,  -81.0,   55, 1.5),
    ("Oklahoma City",  "OK", "South",     35.5,  -97.5,  115, 2.5),
    ("New Orleans",    "LA", "South",     30.5,  -90.5,   65, 4.0),
    ("Birmingham",     "AL", "South",     33.5,  -87.0,   60, 3.0),
    ("Jackson",        "MS", "South",     32.5,  -90.0,   45, 2.0),
    ("Little Rock",    "AR", "South",     35.0,  -92.5,   75, 1.0),
    ("Orlando",        "FL", "South",     28.5,  -81.5,   45, 8.0),
    ("Miami",          "FL", "South",     26.0,  -80.5,   30, 5.0),
    ("Charleston WV",  "WV", "South",     38.5,  -81.5,   50, 0.3),
    ("Denver",         "CO", "West",      39.5, -105.0,  200, 1.0),
    ("Salt Lake City", "UT", "West",      40.5, -112.0,  120, 0.5),
    ("Phoenix",        "AZ", "West",      33.5, -112.0,   75, 3.5),
    ("Las Vegas",      "NV", "West",      36.0, -115.0,   80, 1.5),
    ("Albuquerque",    "NM", "West",      35.0, -106.5,   60, 0.5),
    ("Los Angeles",    "CA", "West",      34.0, -118.0,  380, 4.0),
    ("San Francisco",  "CA", "West",      38.0, -122.0,  300, 3.0),
    ("Seattle",        "WA", "West",      47.5, -122.0,  150, 0.5),
    ("Portland",       "OR", "West",      45.5, -122.5,   80, 0.5),
    ("Boise",          "ID", "West",      43.5, -116.0,   50, 0.3),
]

CITY_DF = pd.DataFrame(CITIES, columns=["city", "state", "region", "lat", "lon", "hdd_w", "cdd_w"])
REGIONS = ["Northeast", "Midwest", "South", "West"]


def grid_points_sql() -> str:
    """SQL predicate selecting the city grid points (works on decimal(7,4) lat/lon columns)."""
    pts = sorted({(float(r.lat), float(r.lon)) for r in CITY_DF.itertuples()})
    return "(" + " OR ".join(f"(latitude = {la} AND longitude = {lo})" for la, lo in pts) + ")"
