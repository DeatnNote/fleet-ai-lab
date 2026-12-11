-- Customer-month features for subscription churn (month = 4-week block). BigQuery Standard SQL.
WITH vm AS (
  SELECT v.customer_id, DIV(w.week, 4) AS month, COUNT(DISTINCT w.vehicle_id) AS vehicles_reporting,
         SUM(w.miles) AS miles
  FROM `{dataset}.weekly` w JOIN `{dataset}.vehicles` v USING (vehicle_id)
  GROUP BY v.customer_id, month
),
bd AS (
  SELECT v.customer_id, DIV(b.week, 4) AS month, COUNT(*) AS breakdowns, SUM(b.downtime_days) AS downtime_days
  FROM `{dataset}.breakdowns` b JOIN `{dataset}.vehicles` v USING (vehicle_id)
  GROUP BY v.customer_id, month
),
tk AS (
  SELECT customer_id, DIV(week, 4) AS month, SUM(tickets) AS tickets FROM `{dataset}.tickets` GROUP BY customer_id, month
),
m AS (
  SELECT cm.customer_id, cm.month, cm.price_increase, c.plan, c.industry, c.fleet_size,
         c.tenure_months_at_start + cm.month AS tenure_months,
         COALESCE(vm.vehicles_reporting, 0) AS vehicles_reporting, COALESCE(vm.miles, 0) AS miles,
         COALESCE(bd.breakdowns, 0) AS breakdowns, COALESCE(bd.downtime_days, 0) AS downtime_days,
         COALESCE(tk.tickets, 0) AS tickets
  FROM `{dataset}.customer_months` cm
  JOIN `{dataset}.customers` c USING (customer_id)
  LEFT JOIN vm USING (customer_id, month)
  LEFT JOIN bd USING (customer_id, month)
  LEFT JOIN tk USING (customer_id, month)
)
SELECT customer_id, month, plan, industry, fleet_size, tenure_months, price_increase, vehicles_reporting,
  SAFE_DIVIDE(SUM(breakdowns) OVER w3, fleet_size) AS breakdowns_per_vehicle_3m,
  SAFE_DIVIDE(SUM(downtime_days) OVER w3, fleet_size) AS downtime_days_per_vehicle_3m,
  SAFE_DIVIDE(SUM(tickets) OVER w3, fleet_size) AS tickets_per_vehicle_3m,
  SAFE_DIVIDE(SUM(miles) OVER w3, SUM(miles) OVER w6) AS miles_share_recent_half
FROM m
WINDOW w3 AS (PARTITION BY customer_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW),
       w6 AS (PARTITION BY customer_id ORDER BY month ROWS BETWEEN 5 PRECEDING AND CURRENT ROW)
