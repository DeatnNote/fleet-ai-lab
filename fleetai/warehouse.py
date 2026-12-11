"""The data warehouse. SQL is written once in BigQuery Standard SQL (sql/*.sql). Locally, sqlglot transpiles it
to DuckDB and runs it on the simulated tables; on GCP, gcp/bigquery_load.py loads the same tables into BigQuery
and the same files run there unchanged."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import sqlglot

SQL = Path(__file__).resolve().parent.parent / "sql"
TABLES = ("customers", "vehicles", "weekly", "faults", "service", "breakdowns", "tickets", "customer_months")


def bigquery_sql(name: str, dataset: str) -> str:
    return (SQL / f"{name}.sql").read_text().replace("{dataset}", dataset)


def to_duckdb(sql_bq: str) -> str:
    return sqlglot.transpile(sql_bq, read="bigquery", write="duckdb")[0]


def connect(fleet, path: str = ":memory:") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(path)
    con.execute("CREATE SCHEMA IF NOT EXISTS fleet")
    for t in TABLES:
        df = getattr(fleet, t)
        con.register("tmp", df)
        con.execute(f"CREATE OR REPLACE TABLE fleet.{t} AS SELECT * FROM tmp")
        con.unregister("tmp")
    return con


def query(con, name: str) -> pd.DataFrame:
    return con.execute(to_duckdb(bigquery_sql(name, "fleet"))).df()
