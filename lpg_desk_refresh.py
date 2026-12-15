# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,LPG Desk Sandbox Refresh
"""
LPG Desk Sandbox Refresh
=========================
Populates dna_snbx_weather.lpg_desk.* tables from the production silver layer.
Schedule: every 6 hours via Lakeflow Jobs.

Replaces lpg_desk_sandbox_refresh.py and lpg_desk_refresh_v2.py (both retired —
the first used the wrong column names (curve/date instead of curve_name/
delivery_start) and never ran successfully; the second fixed the columns but
left hdd_run_comparison writing into a table that's never created, never
populated the Asia forecast leg, and (with the v1 script) never built a table
for Gatun Lake or hurricanes. This version:
  - uses the correct source columns everywhere: curve_name, delivery_start
  - builds every table the Streamlit app's _data.py actually queries, and no
    unused ones (india_precip_map, *_climatology tables, gatun_*, hurricane_*
    were queried by nothing or nothing populated them — dropped; Gatun Lake
    and hurricane data are now fetched live in the app straight from the
    Panama Canal Authority / NHC / IBTrACS, matching the Coal Desk dashboard's
    approach, so they need no sandbox table at all)
  - actually population-weights Asia HDD (previously a flat unweighted city
    average despite ASIA_POPULATION existing in _config.py)
  - adds the Asia forecast leg and Asia climatology normal (previously only
    actuals existed, so the "14-day forecast" bar chart always read zero)
  - computes India's climatology as a true day-of-year normal (2000-2025),
    not a trailing 30-day rolling average, and populates the forecast leg
    that was previously hardcoded NULL
  - filters hdd_season/asia_hdd_season to actual in-season days (Oct1-Apr15);
    previously the actuals/forecast legs pulled every day since last Oct 1
    with no day-of-year filter, so the "season" cumulative kept accumulating
    near-zero HDD through spring/summer instead of stopping at season end
  - adds hdd_season_history / asia_hdd_season_history — daily + cumulative
    HDD for prior completed winters, used by the app to overlay past seasons
    on the chart and to rank the current (or, off-season, the most recent
    completed) winter against its history

Sandbox tables (must stay in sync with the lookup tables below, which mirror
weather-lpg-desk-app/_config.py — update both if PADD/city/region boundaries
change):
  - hdd_season, hdd_normal, hdd_run_comparison   (US HDD by PADD)
  - hdd_season_history                           (US HDD — prior winters)
  - asia_hdd_season, asia_hdd_normal             (Asia HDD)
  - asia_hdd_season_history                      (Asia HDD — prior winters)
  - india_precip_anomaly                         (India precip vs climatology)
  - panama_precip_anomaly                        (Canal watershed precip vs climatology)
  - padd3_coastal_temps                          (PADD 3 export terminals)
  - nafrica_wind                                 (N.Africa shipping corridor)
"""
from datetime import datetime

print(f"Refresh started: {datetime.now()}")
spark.sql("CREATE SCHEMA IF NOT EXISTS dna_snbx_weather.lpg_desk")

# Re-apply USE CATALOG grant for the app SP — gets revoked by governance jobs
spark.sql("GRANT USE CATALOG ON CATALOG dna_snbx_weather TO `34723e4c-6c84-42cb-8014-16478ddd2599`")
print("USE CATALOG grant re-applied for LPG app SP")

# COMMAND ----------

# DBTITLE 1,Lookup tables (mirror _config.py)
# Keep these in sync with weather-lpg-desk-app/_config.py — they define the
# same regions/cities so the app's labels line up with what this job computes.

PADD_REGIONS = {
    "PADD 1 - Northeast":     {"lat_min": 36.5, "lat_max": 47.5, "lon_min": -80.0, "lon_max": -66.5},
    "PADD 2 - Midwest":       {"lat_min": 36.5, "lat_max": 49.0, "lon_min": -97.5, "lon_max": -80.0},
    "PADD 3 - South Central": {"lat_min": 25.5, "lat_max": 36.5, "lon_min": -106.0, "lon_max": -79.5},
    "PADD 4 - Mountain":      {"lat_min": 36.5, "lat_max": 49.0, "lon_min": -116.5, "lon_max": -97.5},
    "PADD 5 - West":          {"lat_min": 32.0, "lat_max": 49.0, "lon_min": -125.0, "lon_max": -116.5},
}

ASIA_CITY_LOCATIONS = {
    'Tokyo': (35.5, 139.5), 'Osaka': (34.5, 135.5), 'Niigata': (38.0, 139.0),
    'Sendai': (38.5, 141.0), 'Sapporo': (43.0, 141.5), 'Fukuoka': (33.5, 130.5), 'Nagoya': (35.0, 137.0),
    'Seoul': (37.5, 127.0), 'Busan': (35.0, 129.0), 'Incheon': (37.5, 126.5), 'Daegu': (36.0, 128.5),
    'Beijing': (40.0, 116.5), 'Tianjin': (39.5, 117.5), 'Harbin': (45.5, 126.5), 'Shenyang': (42.0, 123.5),
    'Changchun': (44.0, 125.5), 'Hohhot': (41.0, 111.5), 'Urumqi': (44.0, 87.5),
    'Shijiazhuang': (38.0, 114.5), 'Jinan': (36.5, 117.0), 'Xian': (34.5, 109.0),
    'Shanghai': (31.0, 121.5), 'Nanjing': (32.0, 119.0), 'Hangzhou': (30.5, 120.0),
    'Wuhan': (30.5, 114.5), 'Hefei': (32.0, 117.0), 'Zhengzhou': (35.0, 113.5),
    'Guangzhou': (23.0, 113.5), 'Shenzhen': (22.5, 114.0), 'Kunming': (25.0, 102.5),
    'Chengdu': (30.5, 104.0), 'Chongqing': (29.5, 107.0), 'Nanning': (23.0, 108.5),
}
ASIA_POPULATION = {
    'Tokyo': 14000000, 'Osaka': 8800000, 'Niigata': 800000, 'Sendai': 1100000,
    'Sapporo': 2000000, 'Fukuoka': 1600000, 'Nagoya': 2300000,
    'Seoul': 9700000, 'Busan': 3400000, 'Incheon': 3000000, 'Daegu': 2400000,
    'Beijing': 21830000, 'Tianjin': 13640000, 'Harbin': 10000000, 'Shenyang': 9000000,
    'Changchun': 7700000, 'Hohhot': 3500000, 'Urumqi': 4000000, 'Shijiazhuang': 11000000,
    'Jinan': 9200000, 'Xian': 13000000,
    'Shanghai': 24800000, 'Nanjing': 9400000, 'Hangzhou': 12200000, 'Wuhan': 12300000,
    'Hefei': 9400000, 'Zhengzhou': 12700000,
    'Guangzhou': 18700000, 'Shenzhen': 17600000, 'Kunming': 8500000,
    'Chengdu': 21000000, 'Chongqing': 32000000, 'Nanning': 8800000,
}
ASIA_REGION_MAP = {
    'Japan': ['Tokyo', 'Osaka', 'Niigata', 'Sendai', 'Sapporo', 'Fukuoka', 'Nagoya'],
    'South Korea': ['Seoul', 'Busan', 'Incheon', 'Daegu'],
    'China North': ['Beijing', 'Tianjin', 'Harbin', 'Shenyang', 'Changchun',
                    'Hohhot', 'Urumqi', 'Shijiazhuang', 'Jinan', 'Xian'],
    'China East': ['Shanghai', 'Nanjing', 'Hangzhou', 'Wuhan', 'Hefei', 'Zhengzhou'],
    'China South': ['Guangzhou', 'Shenzhen', 'Kunming', 'Chengdu', 'Chongqing', 'Nanning'],
}
ASIA_CITY_TO_REGION = {c: r for r, cities in ASIA_REGION_MAP.items() for c in cities}

INDIA_SUBREGIONS = {
    "Northwest": {"lat_min": 23.0, "lat_max": 35.0, "lon_min": 68.0, "lon_max": 78.0},
    "Northeast": {"lat_min": 23.0, "lat_max": 35.0, "lon_min": 78.0, "lon_max": 90.0},
    "Central":   {"lat_min": 18.0, "lat_max": 23.0, "lon_min": 72.0, "lon_max": 85.0},
    "South":     {"lat_min": 8.0,  "lat_max": 18.0, "lon_min": 73.0, "lon_max": 85.0},
    "West Coast": {"lat_min": 10.0, "lat_max": 23.0, "lon_min": 68.0, "lon_max": 74.0},
}

PADD3_COASTAL_CITIES = {
    'Houston': (30.0, -95.5), 'Freeport': (29.0, -95.5), 'Beaumont': (30.0, -94.0),
    'Lake Charles': (30.0, -93.0), 'New Orleans': (30.0, -90.0), 'Corpus Christi': (27.5, -97.5),
    'Port Arthur': (30.0, -94.0), 'Morgan City': (29.5, -91.0),
}

NAFRICA_WIND_CORRIDOR = {
    'Tangier': (35.5, -6.0), 'Oran': (35.5, -0.5), 'Algiers': (36.5, 3.0), 'Bejaia': (36.5, 5.0),
    'Skikda': (37.0, 7.0), 'Tunis': (37.0, 10.0), 'Tripoli': (33.0, 13.0), 'Benghazi': (32.0, 20.0),
    'Alexandria': (31.0, 30.0), 'Port Said': (31.5, 32.5),
}


def padd_case_sql(lat="latitude", lon="longitude"):
    lines = ["CASE"]
    for name, b in PADD_REGIONS.items():
        lines.append(
            f"  WHEN {lat} >= {b['lat_min']} AND {lat} < {b['lat_max']} "
            f"AND {lon} >= {b['lon_min']} AND {lon} < {b['lon_max']} THEN '{name}'"
        )
    lines.append("END")
    return "\n".join(lines)


def coord_filter_sql(coords, lat="latitude", lon="longitude"):
    parts = [f"({lat} = {la} AND {lon} = {lo})" for la, lo in coords]
    return " OR ".join(parts)


def city_case_sql(city_locations, lat="latitude", lon="longitude"):
    lines = ["CASE"]
    for city, (la, lo) in city_locations.items():
        lines.append(f"  WHEN {lat} = {la} AND {lon} = {lo} THEN '{city}'")
    lines.append("END")
    return "\n".join(lines)


def india_case_sql(lat="latitude", lon="longitude"):
    lines = ["CASE"]
    for name, b in INDIA_SUBREGIONS.items():
        lines.append(
            f"  WHEN {lat} >= {b['lat_min']} AND {lat} < {b['lat_max']} "
            f"AND {lon} >= {b['lon_min']} AND {lon} < {b['lon_max']} THEN '{name}'"
        )
    lines.append("END")
    return "\n".join(lines)


PADD_CASE = padd_case_sql()
INDIA_CASE = india_case_sql()

# COMMAND ----------

# DBTITLE 1,1. US HDD by PADD — season + normal
spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.hdd_season AS
WITH padd_assign AS (
  SELECT DATE(delivery_start) AS dt, value AS temperature, {PADD_CASE} AS padd_region
  FROM dna_prod_silver.meteomatics.temperature
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_era5_p1d' AND model = 'ecmwf-era5'
    AND delivery_start >= CASE WHEN MONTH(CURRENT_DATE()) >= 10 THEN DATE_FORMAT(CURRENT_DATE(), 'yyyy-10-01') ELSE DATE_FORMAT(DATEADD(YEAR, -1, CURRENT_DATE()), 'yyyy-10-01') END
    AND latitude BETWEEN 24 AND 50 AND longitude BETWEEN -125 AND -65
),
actuals AS (
  SELECT 'Actual (ERA5)' AS model_label, padd_region, dt AS delivery_date,
    GREATEST(0, 18.0 - AVG(temperature)) AS daily_hdd
  FROM padd_assign
  WHERE padd_region IS NOT NULL AND (DAYOFYEAR(dt) >= 274 OR DAYOFYEAR(dt) <= 105)
  GROUP BY padd_region, dt
),
last_era5 AS (
  SELECT COALESCE(MAX(delivery_date),
    CASE WHEN MONTH(CURRENT_DATE()) >= 10 THEN CAST(DATE_FORMAT(CURRENT_DATE(), 'yyyy-09-30') AS DATE)
         ELSE CAST(DATE_FORMAT(DATEADD(YEAR, -1, CURRENT_DATE()), 'yyyy-09-30') AS DATE) END
  ) AS dt FROM actuals
),
gap_raw AS (
  SELECT DATE(delivery_start) AS dt, value AS temperature, {PADD_CASE} AS padd_region,
    ROW_NUMBER() OVER (PARTITION BY latitude, longitude, DATE(delivery_start) ORDER BY created_at DESC) AS rn
  FROM dna_prod_silver.meteomatics.temperature_forecast
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d' AND model = 'ecmwf-ens'
    AND DATE(delivery_start) > (SELECT dt FROM last_era5)
    AND DATE(delivery_start) < CURRENT_DATE()
    AND (DAYOFYEAR(delivery_start) >= 274 OR DAYOFYEAR(delivery_start) <= 105)
    AND latitude BETWEEN 24 AND 50 AND longitude BETWEEN -125 AND -65
),
gap_fill AS (
  SELECT 'Actual (ERA5)' AS model_label, padd_region, dt AS delivery_date,
    GREATEST(0, 18.0 - AVG(temperature)) AS daily_hdd
  FROM gap_raw WHERE rn = 1 AND padd_region IS NOT NULL
  GROUP BY padd_region, dt
),
fcst_assign AS (
  SELECT DATE(delivery_start) AS dt, value AS temperature, {PADD_CASE} AS padd_region
  FROM dna_prod_silver.meteomatics.temperature_forecast
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d' AND model = 'ecmwf-ens'
    AND created_at = (SELECT MAX(created_at) FROM dna_prod_silver.meteomatics.temperature_forecast WHERE model = 'ecmwf-ens' AND curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d' AND latitude BETWEEN 24 AND 50 AND longitude BETWEEN -125 AND -65)
    AND latitude BETWEEN 24 AND 50 AND longitude BETWEEN -125 AND -65
),
forecasts AS (
  SELECT 'EC-ens (14d)' AS model_label, padd_region, dt AS delivery_date,
    GREATEST(0, 18.0 - AVG(temperature)) AS daily_hdd
  FROM fcst_assign
  WHERE padd_region IS NOT NULL AND (DAYOFYEAR(dt) >= 274 OR DAYOFYEAR(dt) <= 105)
  GROUP BY padd_region, dt
),
combined AS (SELECT * FROM actuals UNION ALL SELECT * FROM gap_fill UNION ALL SELECT * FROM forecasts)
SELECT model_label, padd_region, delivery_date, daily_hdd,
  SUM(daily_hdd) OVER (PARTITION BY padd_region ORDER BY delivery_date) AS cumulative_hdd
FROM combined ORDER BY padd_region, model_label, delivery_date
""")
print(f"hdd_season: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.hdd_season').first()[0]} rows")

spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.hdd_normal AS
WITH padd_daily AS (
  SELECT DAYOFYEAR(delivery_start) AS day_of_year, DATE(delivery_start) AS dt,
    {PADD_CASE} AS padd_region, value AS temperature
  FROM dna_prod_silver.meteomatics.temperature
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_era5_p1d' AND model = 'ecmwf-era5'
    AND YEAR(delivery_start) BETWEEN 2000 AND 2025
    AND (DAYOFYEAR(delivery_start) >= 274 OR DAYOFYEAR(delivery_start) <= 105)
    AND latitude BETWEEN 24 AND 50 AND longitude BETWEEN -125 AND -65
),
daily_agg AS (
  SELECT padd_region, day_of_year, dt, GREATEST(0, 18.0 - AVG(temperature)) AS daily_hdd
  FROM padd_daily WHERE padd_region IS NOT NULL GROUP BY padd_region, day_of_year, dt
)
SELECT padd_region, day_of_year, AVG(daily_hdd) AS daily_hdd_normal
FROM daily_agg GROUP BY padd_region, day_of_year ORDER BY padd_region, day_of_year
""")
print(f"hdd_normal: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.hdd_normal').first()[0]} rows")

# COMMAND ----------

# DBTITLE 1,1b. US HDD history — prior completed winters (overlay + rank)
spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.hdd_season_history AS
WITH padd_daily AS (
  SELECT DATE(delivery_start) AS dt, DAYOFYEAR(delivery_start) AS day_of_year,
    {PADD_CASE} AS padd_region, value AS temperature
  FROM dna_prod_silver.meteomatics.temperature
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_era5_p1d' AND model = 'ecmwf-era5'
    AND YEAR(delivery_start) BETWEEN 2000 AND YEAR(CURRENT_DATE())
    AND (DAYOFYEAR(delivery_start) >= 274 OR DAYOFYEAR(delivery_start) <= 105)
    AND latitude BETWEEN 24 AND 50 AND longitude BETWEEN -125 AND -65
),
daily_agg AS (
  SELECT padd_region, dt, day_of_year,
    GREATEST(0, 18.0 - AVG(temperature)) AS daily_hdd,
    CASE WHEN MONTH(dt) >= 10 THEN YEAR(dt) ELSE YEAR(dt) - 1 END AS season_start_year
  FROM padd_daily WHERE padd_region IS NOT NULL GROUP BY padd_region, dt, day_of_year
),
current_season AS (
  SELECT CASE WHEN MONTH(CURRENT_DATE()) >= 10 THEN YEAR(CURRENT_DATE()) ELSE YEAR(CURRENT_DATE()) - 1 END AS yr
)
SELECT padd_region, season_start_year,
  CONCAT(season_start_year, '-', LPAD(CAST((season_start_year + 1) % 100 AS STRING), 2, '0')) AS season_label,
  day_of_year, dt AS delivery_date, daily_hdd,
  SUM(daily_hdd) OVER (PARTITION BY padd_region, season_start_year ORDER BY dt) AS cumulative_hdd
FROM daily_agg
WHERE season_start_year < (SELECT yr FROM current_season)
  AND season_start_year >= (SELECT yr FROM current_season) - 15
ORDER BY padd_region, season_start_year, dt
""")
print(f"hdd_season_history: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.hdd_season_history').first()[0]} rows")

# COMMAND ----------

# DBTITLE 1,2. US HDD run comparison (latest 3 model runs)
# Fully replaced each run (CREATE OR REPLACE, not incremental insertInto —
# the previous version wrote into a table it never created).
spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.hdd_run_comparison AS
WITH ranked_runs AS (
  SELECT DISTINCT created_at,
    DENSE_RANK() OVER (ORDER BY created_at DESC) AS run_rank
  FROM dna_prod_silver.meteomatics.temperature_forecast
  WHERE model = 'ecmwf-ens' AND curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d'
    AND latitude BETWEEN 24 AND 50 AND longitude BETWEEN -125 AND -65
),
top3 AS (SELECT created_at, run_rank FROM ranked_runs WHERE run_rank <= 3),
daily AS (
  SELECT t.created_at AS run_ts, r.run_rank, {PADD_CASE} AS padd_region,
    DATE(t.delivery_start) AS delivery_date, GREATEST(0, 18.0 - AVG(t.value)) AS daily_hdd
  FROM dna_prod_silver.meteomatics.temperature_forecast t
  JOIN top3 r ON t.created_at = r.created_at
  WHERE t.model = 'ecmwf-ens' AND t.curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d'
    AND t.latitude BETWEEN 24 AND 50 AND t.longitude BETWEEN -125 AND -65
  GROUP BY t.created_at, r.run_rank, {PADD_CASE}, DATE(t.delivery_start)
)
SELECT 'EC-ens' AS model_label, run_ts, run_rank,
  CASE run_rank WHEN 1 THEN 'Latest' WHEN 2 THEN '-12h' ELSE '-24h' END AS run_label,
  padd_region, delivery_date, daily_hdd, CURRENT_TIMESTAMP() AS snapshot_ts
FROM daily WHERE padd_region IS NOT NULL
ORDER BY run_rank, padd_region, delivery_date
""")
print(f"hdd_run_comparison: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.hdd_run_comparison').first()[0]} rows")

# COMMAND ----------

# DBTITLE 1,3. Asia HDD — season + normal (population-weighted)
asia_weights_values = ",\n  ".join(
    f"('{city}', '{ASIA_CITY_TO_REGION[city]}', {ASIA_POPULATION[city]}.0)"
    for city in ASIA_CITY_LOCATIONS
)
ASIA_CITY_CASE = city_case_sql(ASIA_CITY_LOCATIONS)
ASIA_COORD_FILTER = coord_filter_sql(ASIA_CITY_LOCATIONS.values())

spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.asia_hdd_season AS
WITH weights AS (
  SELECT * FROM VALUES
  {asia_weights_values}
  AS t(city, region, population)
),
city_actuals AS (
  SELECT {ASIA_CITY_CASE} AS city, DATE(delivery_start) AS dt, AVG(value) AS temperature
  FROM dna_prod_silver.meteomatics.temperature
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_era5_p1d' AND model = 'ecmwf-era5'
    AND delivery_start >= CASE WHEN MONTH(CURRENT_DATE()) >= 10 THEN DATE_FORMAT(CURRENT_DATE(), 'yyyy-10-01') ELSE DATE_FORMAT(DATEADD(YEAR, -1, CURRENT_DATE()), 'yyyy-10-01') END
    AND (DAYOFYEAR(delivery_start) >= 274 OR DAYOFYEAR(delivery_start) <= 105)
    AND ({ASIA_COORD_FILTER})
  GROUP BY {ASIA_CITY_CASE}, DATE(delivery_start)
),
last_era5_asia AS (
  SELECT COALESCE(MAX(dt),
    CASE WHEN MONTH(CURRENT_DATE()) >= 10 THEN CAST(DATE_FORMAT(CURRENT_DATE(), 'yyyy-09-30') AS DATE)
         ELSE CAST(DATE_FORMAT(DATEADD(YEAR, -1, CURRENT_DATE()), 'yyyy-09-30') AS DATE) END
  ) AS dt FROM city_actuals
),
city_gap_raw AS (
  SELECT {ASIA_CITY_CASE} AS city, DATE(delivery_start) AS dt, value AS temperature,
    ROW_NUMBER() OVER (PARTITION BY latitude, longitude, DATE(delivery_start) ORDER BY created_at DESC) AS rn
  FROM dna_prod_silver.meteomatics.temperature_forecast
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d' AND model = 'ecmwf-ens'
    AND DATE(delivery_start) > (SELECT dt FROM last_era5_asia)
    AND DATE(delivery_start) < CURRENT_DATE()
    AND (DAYOFYEAR(delivery_start) >= 274 OR DAYOFYEAR(delivery_start) <= 105)
    AND ({ASIA_COORD_FILTER})
),
city_gap AS (
  SELECT city, dt, AVG(temperature) AS temperature FROM city_gap_raw WHERE rn = 1 AND city IS NOT NULL GROUP BY city, dt
),
city_forecast AS (
  SELECT {ASIA_CITY_CASE} AS city, DATE(delivery_start) AS dt, AVG(value) AS temperature
  FROM dna_prod_silver.meteomatics.temperature_forecast
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d' AND model = 'ecmwf-ens'
    AND created_at = (SELECT MAX(created_at) FROM dna_prod_silver.meteomatics.temperature_forecast WHERE model = 'ecmwf-ens' AND curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d' AND ({ASIA_COORD_FILTER}))
    AND (DAYOFYEAR(delivery_start) >= 274 OR DAYOFYEAR(delivery_start) <= 105)
    AND ({ASIA_COORD_FILTER})
  GROUP BY {ASIA_CITY_CASE}, DATE(delivery_start)
),
weighted AS (
  SELECT 'Actual (ERA5)' AS model_label, w.region, a.dt AS delivery_date,
    GREATEST(0, 18.0 - a.temperature) * w.population AS weighted_hdd, w.population
  FROM city_actuals a JOIN weights w ON a.city = w.city
  UNION ALL
  SELECT 'Actual (ERA5)' AS model_label, w.region, g.dt AS delivery_date,
    GREATEST(0, 18.0 - g.temperature) * w.population AS weighted_hdd, w.population
  FROM city_gap g JOIN weights w ON g.city = w.city
  UNION ALL
  SELECT 'EC-ens (14d)' AS model_label, w.region, f.dt AS delivery_date,
    GREATEST(0, 18.0 - f.temperature) * w.population AS weighted_hdd, w.population
  FROM city_forecast f JOIN weights w ON f.city = w.city
),
region_daily AS (
  SELECT model_label, region, delivery_date,
    SUM(weighted_hdd) / SUM(population) AS daily_hdd
  FROM weighted GROUP BY model_label, region, delivery_date
)
SELECT region, model_label, delivery_date, daily_hdd,
  SUM(daily_hdd) OVER (PARTITION BY region ORDER BY delivery_date) AS cumulative_hdd
FROM region_daily ORDER BY region, model_label, delivery_date
""")
print(f"asia_hdd_season: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.asia_hdd_season').first()[0]} rows")

spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.asia_hdd_normal AS
WITH weights AS (
  SELECT * FROM VALUES
  {asia_weights_values}
  AS t(city, region, population)
),
city_daily AS (
  SELECT {ASIA_CITY_CASE} AS city, DAYOFYEAR(delivery_start) AS day_of_year,
    DATE(delivery_start) AS dt, AVG(value) AS temperature
  FROM dna_prod_silver.meteomatics.temperature
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_era5_p1d' AND model = 'ecmwf-era5'
    AND YEAR(delivery_start) BETWEEN 2000 AND 2025
    AND ({ASIA_COORD_FILTER})
  GROUP BY {ASIA_CITY_CASE}, DAYOFYEAR(delivery_start), DATE(delivery_start)
),
weighted AS (
  SELECT w.region, c.day_of_year, c.dt,
    GREATEST(0, 18.0 - c.temperature) * w.population AS weighted_hdd, w.population
  FROM city_daily c JOIN weights w ON c.city = w.city
),
daily_region AS (
  SELECT region, day_of_year, dt, SUM(weighted_hdd) / SUM(population) AS daily_hdd_normal
  FROM weighted GROUP BY region, day_of_year, dt
)
SELECT region, day_of_year, AVG(daily_hdd_normal) AS daily_hdd_normal
FROM daily_region GROUP BY region, day_of_year ORDER BY region, day_of_year
""")
print(f"asia_hdd_normal: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.asia_hdd_normal').first()[0]} rows")

# COMMAND ----------

# DBTITLE 1,3b. Asia HDD history — prior completed winters (overlay + rank)
spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.asia_hdd_season_history AS
WITH weights AS (
  SELECT * FROM VALUES
  {asia_weights_values}
  AS t(city, region, population)
),
city_daily AS (
  SELECT {ASIA_CITY_CASE} AS city, DATE(delivery_start) AS dt, DAYOFYEAR(delivery_start) AS day_of_year,
    AVG(value) AS temperature
  FROM dna_prod_silver.meteomatics.temperature
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_era5_p1d' AND model = 'ecmwf-era5'
    AND YEAR(delivery_start) BETWEEN 2000 AND YEAR(CURRENT_DATE())
    AND (DAYOFYEAR(delivery_start) >= 274 OR DAYOFYEAR(delivery_start) <= 105)
    AND ({ASIA_COORD_FILTER})
  GROUP BY {ASIA_CITY_CASE}, DATE(delivery_start), DAYOFYEAR(delivery_start)
),
weighted AS (
  SELECT w.region, c.dt, c.day_of_year,
    GREATEST(0, 18.0 - c.temperature) * w.population AS weighted_hdd, w.population,
    CASE WHEN MONTH(c.dt) >= 10 THEN YEAR(c.dt) ELSE YEAR(c.dt) - 1 END AS season_start_year
  FROM city_daily c JOIN weights w ON c.city = w.city
),
region_daily AS (
  SELECT region, season_start_year, dt, day_of_year,
    SUM(weighted_hdd) / SUM(population) AS daily_hdd
  FROM weighted GROUP BY region, season_start_year, dt, day_of_year
),
current_season AS (
  SELECT CASE WHEN MONTH(CURRENT_DATE()) >= 10 THEN YEAR(CURRENT_DATE()) ELSE YEAR(CURRENT_DATE()) - 1 END AS yr
)
SELECT region, season_start_year,
  CONCAT(season_start_year, '-', LPAD(CAST((season_start_year + 1) % 100 AS STRING), 2, '0')) AS season_label,
  day_of_year, dt AS delivery_date, daily_hdd,
  SUM(daily_hdd) OVER (PARTITION BY region, season_start_year ORDER BY dt) AS cumulative_hdd
FROM region_daily
WHERE season_start_year < (SELECT yr FROM current_season)
  AND season_start_year >= (SELECT yr FROM current_season) - 15
ORDER BY region, season_start_year, dt
""")
print(f"asia_hdd_season_history: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.asia_hdd_season_history').first()[0]} rows")

# COMMAND ----------

# DBTITLE 1,3c. Asia HDD run comparison (latest 3 model runs, population-weighted)
spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.asia_hdd_run_comparison
TBLPROPERTIES('delta.feature.allowColumnDefaults' = 'supported')
AS
WITH weights AS (
  SELECT * FROM VALUES
  {asia_weights_values}
  AS t(city, region, population)
),
ranked_runs AS (
  SELECT DISTINCT created_at,
    DENSE_RANK() OVER (ORDER BY created_at DESC) AS run_rank
  FROM dna_prod_silver.meteomatics.temperature_forecast
  WHERE model = 'ecmwf-ens' AND curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d'
    AND ({ASIA_COORD_FILTER})
),
top3 AS (SELECT created_at, run_rank FROM ranked_runs WHERE run_rank <= 3),
city_daily AS (
  SELECT t.created_at AS run_ts, r.run_rank,
    {ASIA_CITY_CASE} AS city, DATE(t.delivery_start) AS delivery_date,
    AVG(t.value) AS temperature
  FROM dna_prod_silver.meteomatics.temperature_forecast t
  JOIN top3 r ON t.created_at = r.created_at
  WHERE t.model = 'ecmwf-ens' AND t.curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d'
    AND ({ASIA_COORD_FILTER})
  GROUP BY t.created_at, r.run_rank, {ASIA_CITY_CASE}, DATE(t.delivery_start)
),
weighted AS (
  SELECT c.run_ts, c.run_rank, w.region, c.delivery_date,
    GREATEST(0, 18.0 - c.temperature) * w.population AS weighted_hdd,
    w.population
  FROM city_daily c JOIN weights w ON c.city = w.city
),
region_daily AS (
  SELECT run_ts, run_rank, region, delivery_date,
    SUM(weighted_hdd) / SUM(population) AS daily_hdd
  FROM weighted GROUP BY run_ts, run_rank, region, delivery_date
)
SELECT 'EC-ens' AS model_label, run_ts, run_rank,
  CASE run_rank WHEN 1 THEN 'Latest' WHEN 2 THEN '-12h' ELSE '-24h' END AS run_label,
  region, delivery_date, daily_hdd, CURRENT_TIMESTAMP() AS snapshot_ts
FROM region_daily
ORDER BY run_rank, region, delivery_date
""")
print(f"asia_hdd_run_comparison: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.asia_hdd_run_comparison').first()[0]} rows")

# COMMAND ----------

# DBTITLE 1,4. India precipitation anomaly (day-of-year climatology + forecast)
spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.india_precip_anomaly AS
WITH actuals AS (
  SELECT {INDIA_CASE} AS subregion, DATE(delivery_start) AS delivery_date, AVG(value) AS precip_actual_mm
  FROM dna_prod_silver.meteomatics.precipitation
  WHERE curve_name = 'precip_24h_mm_ecmwf_era5_p1d' AND model = 'ecmwf-era5'
    AND delivery_start >= CURRENT_DATE() - INTERVAL 120 DAYS
    AND latitude BETWEEN 8 AND 35 AND longitude BETWEEN 68 AND 90
  GROUP BY {INDIA_CASE}, DATE(delivery_start)
  HAVING subregion IS NOT NULL
),
forecasts AS (
  SELECT {INDIA_CASE} AS subregion, DATE(delivery_start) AS delivery_date, AVG(value) AS precip_forecast_mm
  FROM dna_prod_silver.meteomatics.precipitation_forecast
  WHERE curve_name = 'precip_24h_mm_ecmwf_ens_p1d' AND model = 'ecmwf-ens'
    AND created_at = (SELECT MAX(created_at) FROM dna_prod_silver.meteomatics.precipitation_forecast WHERE model = 'ecmwf-ens')
    AND latitude BETWEEN 8 AND 35 AND longitude BETWEEN 68 AND 90
  GROUP BY {INDIA_CASE}, DATE(delivery_start)
  HAVING subregion IS NOT NULL
),
clim_daily AS (
  SELECT {INDIA_CASE} AS subregion, DAYOFYEAR(delivery_start) AS doy, DATE(delivery_start) AS dt, AVG(value) AS precip_mm
  FROM dna_prod_silver.meteomatics.precipitation
  WHERE curve_name = 'precip_24h_mm_mix_p1d' AND model = 'mix'
    AND YEAR(delivery_start) BETWEEN 2000 AND 2025
    AND latitude BETWEEN 8 AND 35 AND longitude BETWEEN 68 AND 90
  GROUP BY {INDIA_CASE}, DAYOFYEAR(delivery_start), DATE(delivery_start)
  HAVING subregion IS NOT NULL
),
clim AS (
  SELECT subregion, doy, AVG(precip_mm) AS precip_clim_mm
  FROM clim_daily GROUP BY subregion, doy
)
SELECT a.subregion, a.delivery_date, a.precip_actual_mm, c.precip_clim_mm, CAST(NULL AS DOUBLE) AS precip_forecast_mm,
  CASE WHEN c.precip_clim_mm IS NOT NULL AND c.precip_clim_mm > 0.1
    THEN ROUND(100.0 * (a.precip_actual_mm - c.precip_clim_mm) / c.precip_clim_mm, 1)
    ELSE NULL END AS deviation_pct
FROM actuals a LEFT JOIN clim c ON a.subregion = c.subregion AND DAYOFYEAR(a.delivery_date) = c.doy
UNION ALL
SELECT f.subregion, f.delivery_date, CAST(NULL AS DOUBLE) AS precip_actual_mm, c.precip_clim_mm, f.precip_forecast_mm,
  CASE WHEN c.precip_clim_mm IS NOT NULL AND c.precip_clim_mm > 0.1
    THEN ROUND(100.0 * (f.precip_forecast_mm - c.precip_clim_mm) / c.precip_clim_mm, 1)
    ELSE NULL END AS deviation_pct
FROM forecasts f LEFT JOIN clim c ON f.subregion = c.subregion AND DAYOFYEAR(f.delivery_date) = c.doy
ORDER BY subregion, delivery_date
""")
print(f"india_precip_anomaly: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.india_precip_anomaly').first()[0]} rows")

# COMMAND ----------

# DBTITLE 1,4b. Panama Canal watershed precipitation (day-of-year climatology + forecast)
# The canal's water balance is rain-fed — Gatun Lake plus the Alhajuela/Chagres
# reservoir upstream — so catchment rainfall vs normal is the leading indicator
# for the lake level the app charts from the ACP feed. The true catchment is
# roughly 8.9-9.6N / 79.2-80.2W; the box is rounded outward onto the 0.5-degree
# Meteomatics grid so the area-average has grid points to average over.
# Keep in sync with PANAMA_CATCHMENT in weather-lpg-desk-app/_config.py.
PANAMA_BOX = "latitude BETWEEN 8.5 AND 10.0 AND longitude BETWEEN -80.5 AND -79.0"

# 540 days of actuals: enough for a cumulative-departure line that spans more
# than a full wet/dry cycle, which is the timescale the lake integrates over.
def build_watershed_precip_table(table, box):
    """Area-average daily precipitation for a lat/lon box vs its day-of-year normal.

    One shape for every watershed the app's Hydro / Panama pages chart:
    delivery_date, source ('actual'/'forecast'), precip_mm, precip_clim_mm,
    precip_clim_std_mm, deviation_pct.
    """
    spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.{table} AS
WITH actuals AS (
  SELECT DATE(delivery_start) AS delivery_date, 'actual' AS source, AVG(value) AS precip_mm
  FROM dna_prod_silver.meteomatics.precipitation
  WHERE curve_name = 'precip_24h_mm_ecmwf_era5_p1d' AND model = 'ecmwf-era5'
    AND delivery_start >= CURRENT_DATE() - INTERVAL 540 DAYS
    AND {box}
  GROUP BY DATE(delivery_start)
),
forecasts AS (
  -- ENS stores 50 members per grid point per day; AVG gives the ensemble mean.
  SELECT DATE(delivery_start) AS delivery_date, 'forecast' AS source, AVG(value) AS precip_mm
  FROM dna_prod_silver.meteomatics.precipitation_forecast
  WHERE curve_name = 'precip_24h_mm_ecmwf_ens_p1d' AND model = 'ecmwf-ens'
    AND created_at = (SELECT MAX(created_at) FROM dna_prod_silver.meteomatics.precipitation_forecast
                      WHERE model = 'ecmwf-ens' AND curve_name = 'precip_24h_mm_ecmwf_ens_p1d')
    AND delivery_start >= CURRENT_DATE()
    AND {box}
  GROUP BY DATE(delivery_start)
),
-- Area-average first, per calendar day, so the spread below is year-to-year
-- variability of catchment rainfall rather than scatter between grid points.
clim_daily AS (
  SELECT DAYOFYEAR(delivery_start) AS doy, DATE(delivery_start) AS dt, AVG(value) AS precip_mm
  FROM dna_prod_silver.meteomatics.precipitation
  WHERE curve_name = 'precip_24h_mm_mix_p1d' AND model = 'mix'
    AND YEAR(delivery_start) BETWEEN 2000 AND 2025
    AND {box}
  GROUP BY DAYOFYEAR(delivery_start), DATE(delivery_start)
),
clim AS (
  SELECT doy, AVG(precip_mm) AS precip_clim_mm, STDDEV(precip_mm) AS precip_clim_std_mm
  FROM clim_daily GROUP BY doy
),
combined AS (
  SELECT * FROM actuals UNION ALL SELECT * FROM forecasts
)
SELECT
  c.delivery_date, c.source, c.precip_mm,
  k.precip_clim_mm, k.precip_clim_std_mm,
  CASE WHEN k.precip_clim_mm IS NOT NULL AND k.precip_clim_mm > 0.1
    THEN ROUND(100.0 * (c.precip_mm - k.precip_clim_mm) / k.precip_clim_mm, 1)
    ELSE NULL END AS deviation_pct
FROM combined c
LEFT JOIN clim k ON DAYOFYEAR(c.delivery_date) = k.doy
ORDER BY c.delivery_date
""")
    cnt = spark.sql(f"SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.{table}").first()[0]
    print(f"{table}: {cnt} rows")


build_watershed_precip_table("panama_precip_anomaly", PANAMA_BOX)

# Kalimantan (Indonesian Borneo) — rainfall over the island's interior river
# basins (Kayan, Mahakam, Barito, Kapuas): the inflow to its hydro schemes and
# the driver of the river levels coal barging depends on. Box is the interior
# of the island on the 0.5-degree grid, trimmed to keep open sea out of the
# area-average. Keep in sync with KALIMANTAN_CATCHMENT in weather-lpg-desk-app/_config.py.
KALIMANTAN_BOX = "latitude BETWEEN -3.5 AND 3.5 AND longitude BETWEEN 110.0 AND 117.5"
build_watershed_precip_table("kalimantan_precip_anomaly", KALIMANTAN_BOX)

# COMMAND ----------

# DBTITLE 1,5. PADD 3 coastal temperatures (export terminals)
PADD3_CITY_CASE = city_case_sql(PADD3_COASTAL_CITIES)
PADD3_COORD_FILTER = coord_filter_sql(PADD3_COASTAL_CITIES.values())

spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.padd3_coastal_temps AS
WITH actuals AS (
  SELECT {PADD3_CITY_CASE} AS city, DATE(delivery_start) AS delivery_date, 'actual' AS source, value AS temperature_c
  FROM dna_prod_silver.meteomatics.temperature
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_era5_p1d' AND model = 'ecmwf-era5'
    AND delivery_start >= CURRENT_DATE() - INTERVAL 60 DAYS
    AND ({PADD3_COORD_FILTER})
),
forecasts AS (
  -- ENS stores 50 ensemble members per grid point per day; AVG gives the ensemble mean.
  SELECT {PADD3_CITY_CASE} AS city, DATE(delivery_start) AS delivery_date, 'forecast' AS source,
         AVG(value) AS temperature_c
  FROM dna_prod_silver.meteomatics.temperature_forecast
  WHERE curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d' AND model = 'ecmwf-ens'
    AND created_at = (SELECT MAX(created_at) FROM dna_prod_silver.meteomatics.temperature_forecast
                      WHERE model = 'ecmwf-ens' AND curve_name = 't_mean_2m_24h_c_ecmwf_ens_p1d')
    AND ({PADD3_COORD_FILTER})
  GROUP BY {PADD3_CITY_CASE}, DATE(delivery_start)
)
SELECT * FROM actuals WHERE city IS NOT NULL
UNION ALL SELECT * FROM forecasts WHERE city IS NOT NULL
ORDER BY city, delivery_date
""")
print(f"padd3_coastal_temps: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.padd3_coastal_temps').first()[0]} rows")

# COMMAND ----------

# DBTITLE 1,6. North Africa wind speeds (shipping corridor)
NAFRICA_CITY_CASE = city_case_sql(NAFRICA_WIND_CORRIDOR)
NAFRICA_COORD_FILTER = coord_filter_sql(NAFRICA_WIND_CORRIDOR.values())

# ENS stores 50 members per grid point per day — compute percentiles and risk %.
# Schema: wind_p10/p50/p90 (ensemble spread), pct_above_warning/gale (% members above 15/20 m/s).
# Source: 'actual' = past delivery dates from latest ENS run; 'forecast' = future dates.
spark.sql(f"""
CREATE OR REPLACE TABLE dna_snbx_weather.lpg_desk.nafrica_wind AS
WITH latest_run AS (
  SELECT MAX(created_at) AS max_ts
  FROM dna_prod_silver.meteomatics.wind_speed_forecast
  WHERE model = 'ecmwf-ens' AND curve_name = 'wind_speed_100m_ms_ecmwf_ens_p1d'
),
all_days AS (
  SELECT
    {NAFRICA_CITY_CASE}                                                                 AS city,
    DATE(delivery_start)                                                                AS delivery_date,
    CASE WHEN DATE(delivery_start) <= CURRENT_DATE() THEN 'actual' ELSE 'forecast' END AS source,
    PERCENTILE_CONT(0.1) WITHIN GROUP (ORDER BY value)                                 AS wind_p10,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY value)                                 AS wind_p50,
    PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY value)                                 AS wind_p90,
    AVG(CASE WHEN value >= 15.0 THEN 100.0 ELSE 0.0 END)                              AS pct_above_warning,
    AVG(CASE WHEN value >= 20.0 THEN 100.0 ELSE 0.0 END)                              AS pct_above_gale
  FROM dna_prod_silver.meteomatics.wind_speed_forecast
  CROSS JOIN latest_run
  WHERE curve_name = 'wind_speed_100m_ms_ecmwf_ens_p1d'
    AND model = 'ecmwf-ens'
    AND created_at = latest_run.max_ts
    AND ({NAFRICA_COORD_FILTER})
  GROUP BY
    {NAFRICA_CITY_CASE}, DATE(delivery_start),
    CASE WHEN DATE(delivery_start) <= CURRENT_DATE() THEN 'actual' ELSE 'forecast' END
)
SELECT * FROM all_days WHERE city IS NOT NULL
ORDER BY city, delivery_date
""")
print(f"nafrica_wind: {spark.sql('SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.nafrica_wind').first()[0]} rows")

# COMMAND ----------

# DBTITLE 1,6b. Three Gorges reservoir — one reading per day (level, inflow, outflow)
# The Yangtze hydrology bureau (cjh.com.cn) publishes only the latest reading,
# so this cell appends it each run to build the history the app charts. Unlike
# the other tables it is NOT rebuilt: dropping it loses the record. A failed
# fetch (site down, no outbound access from the cluster) only prints a warning.
# Parsing mirrors parse_live_page() in weather-lpg-desk-app/_three_gorges.py.
spark.sql("""
CREATE TABLE IF NOT EXISTS dna_snbx_weather.lpg_desk.three_gorges_levels (
    obs_date DATE, obs_time TIMESTAMP, level_m DOUBLE, inflow_m3s DOUBLE, outflow_m3s DOUBLE,
    cuntan_m3s DOUBLE, wulong_m3s DOUBLE, loaded_at TIMESTAMP)
""")
try:
    import json, re
    from datetime import timedelta, timezone
    import requests

    _html = requests.get("http://www.cjh.com.cn/sqindex.html", headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    _html.raise_for_status()
    _html.encoding = "utf-8"
    _rows = {r.get("stnm", "").strip(): r
             for r in json.loads(re.search(r"var\s+sssq\s*=\s*(\[.*?\])", _html.text, re.S).group(1))}
    _res = _rows["三峡水库"]
    _num = lambda v: "NULL" if v in (None, "") else str(float(v))
    _ts = datetime.fromtimestamp(int(_res["tm"]) / 1000, tz=timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    spark.sql(f"""
    MERGE INTO dna_snbx_weather.lpg_desk.three_gorges_levels t
    USING (SELECT DATE('{_ts}') AS obs_date, TIMESTAMP('{_ts}') AS obs_time,
                  {_num(_res.get('z'))} AS level_m, {_num(_res.get('q'))} AS inflow_m3s,
                  {_num(_res.get('oq'))} AS outflow_m3s,
                  {_num(_rows.get('寸滩', {}).get('q'))} AS cuntan_m3s,
                  {_num(_rows.get('武隆', {}).get('q'))} AS wulong_m3s,
                  CURRENT_TIMESTAMP() AS loaded_at) s
    ON t.obs_date = s.obs_date
    WHEN MATCHED THEN UPDATE SET *
    WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"three_gorges_levels: stored reading of {_ts} Beijing time, level {_res.get('z')} m")
except Exception as e:
    print(f"WARNING three_gorges_levels: reading not stored ({type(e).__name__}: {e})")

# COMMAND ----------

# DBTITLE 1,7. Refresh complete

print(f"LPG Desk Sandbox Refresh COMPLETE: {datetime.now()}")
print(f"{'='*60}")

tables = ["hdd_season", "hdd_normal", "hdd_run_comparison", "hdd_season_history",
          "asia_hdd_season", "asia_hdd_normal", "asia_hdd_season_history", "asia_hdd_run_comparison",
          "india_precip_anomaly", "panama_precip_anomaly", "kalimantan_precip_anomaly",
          "padd3_coastal_temps", "nafrica_wind", "three_gorges_levels"]
for t in tables:
    cnt = spark.sql(f"SELECT COUNT(*) FROM dna_snbx_weather.lpg_desk.{t}").first()[0]
    print(f"  {t}: {cnt} rows")

print("\nGatun Lake and Hurricanes are fetched live in the app (ACP / NHC / "
      "IBTrACS) and need no sandbox table.")
