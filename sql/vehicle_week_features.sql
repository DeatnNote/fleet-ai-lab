-- Vehicle-week features for breakdown prediction. BigQuery Standard SQL; run locally on DuckDB via sqlglot.
-- One row per vehicle per reporting week, using only data up to and including that week.
WITH codes AS (
  SELECT vehicle_id, week,
    SUM(IF(code = 'P0299', count, 0)) AS p0299, SUM(IF(code = 'P0234', count, 0)) AS p0234,
    SUM(IF(code = 'P0217', count, 0)) AS p0217, SUM(IF(code = 'P0128', count, 0)) AS p0128,
    SUM(IF(code = 'C0040', count, 0)) AS c0040, SUM(IF(code = 'C0265', count, 0)) AS c0265,
    SUM(IF(code = 'P0562', count, 0)) AS p0562, SUM(IF(code = 'U0100', count, 0)) AS u0100,
    SUM(IF(code = 'P0730', count, 0)) AS p0730, SUM(IF(code = 'P0868', count, 0)) AS p0868,
    SUM(IF(code IN ('P0456', 'P0457', 'B1318'), count, 0)) AS benign_codes,
    SUM(count) AS all_codes
  FROM `{dataset}.faults` GROUP BY vehicle_id, week
),
svc AS (
  SELECT vehicle_id, week, MAX(IF(kind = 'scheduled_service', odometer, NULL)) AS service_odo,
         MAX(IF(kind = 'breakdown_repair', 1, 0)) AS repaired
  FROM `{dataset}.service` GROUP BY vehicle_id, week
),
base AS (
  SELECT w.vehicle_id, w.week, w.miles, w.engine_hours, w.idle_hours, w.coolant_max_c, w.battery_min_v, w.odometer,
         COALESCE(c.p0299, 0) AS p0299, COALESCE(c.p0234, 0) AS p0234, COALESCE(c.p0217, 0) AS p0217,
         COALESCE(c.p0128, 0) AS p0128, COALESCE(c.c0040, 0) AS c0040, COALESCE(c.c0265, 0) AS c0265,
         COALESCE(c.p0562, 0) AS p0562, COALESCE(c.u0100, 0) AS u0100, COALESCE(c.p0730, 0) AS p0730,
         COALESCE(c.p0868, 0) AS p0868, COALESCE(c.benign_codes, 0) AS benign_codes, COALESCE(c.all_codes, 0) AS all_codes,
         s.service_odo, COALESCE(s.repaired, 0) AS repaired
  FROM `{dataset}.weekly` w
  LEFT JOIN codes c USING (vehicle_id, week)
  LEFT JOIN svc s USING (vehicle_id, week)
)
SELECT
  b.vehicle_id, b.week, v.customer_id, v.model, v.region, cu.industry,
  2025 - v.model_year AS age_years,
  b.odometer,
  SUM(b.miles) OVER w4 / 4 AS miles_per_week_4w,
  SAFE_DIVIDE(SUM(b.idle_hours) OVER w4, SUM(b.engine_hours) OVER w4) AS idle_share_4w,
  MAX(b.coolant_max_c) OVER w2 AS coolant_max_2w,
  MAX(b.coolant_max_c) OVER w2 - AVG(b.coolant_max_c) OVER wbase AS coolant_vs_baseline,
  MIN(b.battery_min_v) OVER w2 AS battery_min_2w,
  MIN(b.battery_min_v) OVER w2 - AVG(b.battery_min_v) OVER wbase AS battery_vs_baseline,
  SUM(b.p0299 + b.p0234) OVER w2 AS charge_air_codes_2w, SUM(b.p0299 + b.p0234) OVER w6 AS charge_air_codes_6w,
  SUM(b.p0217) OVER w2 AS overheat_codes_2w, SUM(b.p0128) OVER w6 AS thermostat_codes_6w,
  SUM(b.c0040 + b.c0265) OVER w2 AS brake_codes_2w, SUM(b.c0040 + b.c0265) OVER w6 AS brake_codes_6w,
  SUM(b.p0562 + b.u0100) OVER w2 AS voltage_codes_2w, SUM(b.p0562 + b.u0100) OVER w6 AS voltage_codes_6w,
  SUM(b.p0730 + b.p0868) OVER w2 AS transmission_codes_2w, SUM(b.p0730 + b.p0868) OVER w6 AS transmission_codes_6w,
  SUM(b.benign_codes) OVER w6 AS benign_codes_6w,
  SUM(b.all_codes) OVER w2 AS all_codes_2w,
  b.odometer - COALESCE(LAST_VALUE(b.service_odo IGNORE NULLS) OVER wall, v.odometer_start) AS miles_since_service,
  SUM(b.repaired) OVER w52 AS breakdowns_52w
FROM base b
JOIN `{dataset}.vehicles` v USING (vehicle_id)
JOIN `{dataset}.customers` cu ON cu.customer_id = v.customer_id
WINDOW
  w2 AS (PARTITION BY b.vehicle_id ORDER BY b.week ROWS BETWEEN 1 PRECEDING AND CURRENT ROW),
  w4 AS (PARTITION BY b.vehicle_id ORDER BY b.week ROWS BETWEEN 3 PRECEDING AND CURRENT ROW),
  w6 AS (PARTITION BY b.vehicle_id ORDER BY b.week ROWS BETWEEN 5 PRECEDING AND CURRENT ROW),
  w52 AS (PARTITION BY b.vehicle_id ORDER BY b.week ROWS BETWEEN 51 PRECEDING AND CURRENT ROW),
  wbase AS (PARTITION BY b.vehicle_id ORDER BY b.week ROWS BETWEEN 26 PRECEDING AND 3 PRECEDING),
  wall AS (PARTITION BY b.vehicle_id ORDER BY b.week ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
