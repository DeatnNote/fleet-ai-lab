-- Labels, kept apart from features: did the vehicle break down in the next two weeks?
SELECT w.vehicle_id, w.week,
       IF(EXISTS (SELECT 1 FROM `{dataset}.breakdowns` b
                  WHERE b.vehicle_id = w.vehicle_id AND b.week BETWEEN w.week + 1 AND w.week + 2), 1, 0) AS breakdown_next_2w
FROM `{dataset}.weekly` w
