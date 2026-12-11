-- Did the customer cancel in the next three months?
SELECT a.customer_id, a.month,
       IF(EXISTS (SELECT 1 FROM `{dataset}.customer_months` b WHERE b.customer_id = a.customer_id
                  AND b.month BETWEEN a.month + 1 AND a.month + 3 AND b.churned_this_month = 1), 1, 0) AS churn_next_3m
FROM `{dataset}.customer_months` a
WHERE a.churned_this_month = 0
