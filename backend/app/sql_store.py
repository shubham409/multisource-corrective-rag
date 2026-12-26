"""Small read-only SQLite business database for Phase B (SQL + Docs Multi-Source Router).

Auto-creates and seeds backend/northstar.db with customers, orders, and SLA incidents.
All LLM-generated SQL runs strictly in read-only mode with SELECT-only validation.
"""

from pathlib import Path
import re
import sqlite3
from typing import Any

from google.genai import types

from . import config, rag

SQL_DB_PATH: Path = config.BASE_DIR / "northstar.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    plan TEXT NOT NULL,         -- 'Enterprise' | 'Pro' | 'Starter'
    city TEXT NOT NULL,
    active INTEGER NOT NULL     -- 1 = active, 0 = paused
);

CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    sku TEXT NOT NULL,          -- matches SKUs in northstar_ops_codes.txt
    bags INTEGER NOT NULL,
    total_usd REAL NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,       -- 'delivered' | 'pending' | 'refunded'
    FOREIGN KEY (customer_id) REFERENCES customers(id)
);

CREATE TABLE IF NOT EXISTS sla_incidents (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    quarter TEXT NOT NULL,      -- e.g. '2026-Q3', '2026-Q4'
    delay_minutes INTEGER NOT NULL,
    reason TEXT NOT NULL,
    resolved INTEGER NOT NULL,  -- 1 = resolved, 0 = open
    FOREIGN KEY (customer_id) REFERENCES customers(id)
);
"""

SEED_CUSTOMERS = [
    (1, "Cascade Tech HQ", "Enterprise", "Portland", 1),
    (2, "Harborline Studios", "Enterprise", "Seattle", 1),
    (3, "Pinecone Design Co", "Pro", "Portland", 1),
    (4, "Alder Health Clinic", "Enterprise", "Eugene", 1),
    (5, "Beacon Coworking", "Pro", "Portland", 1),
    (6, "Riverfront Bakery", "Starter", "Vancouver", 0),
]

SEED_ORDERS = [
    (101, 1, "MC-12OZ-WB", 40, 448.0, "2026-10-05", "delivered"),
    (102, 2, "SO-12OZ-GD", 20, 380.0, "2026-10-12", "delivered"),
    (103, 1, "DC-12OZ-ES", 15, 255.0, "2026-11-02", "delivered"),
    (104, 4, "MC-12OZ-WB", 30, 336.0, "2026-11-18", "delivered"),
    (105, 3, "SO-12OZ-GD", 10, 195.0, "2026-11-22", "pending"),
    (106, 5, "MC-12OZ-WB", 20, 224.0, "2026-12-01", "delivered"),
    (107, 2, "DC-12OZ-ES", 10, 170.0, "2026-12-04", "refunded"),
    (108, 6, "MC-12OZ-WB", 5, 80.0, "2026-09-15", "delivered"),
]

SEED_INCIDENTS = [
    (1, 1, "2026-Q4", 95, "Carrier delay during rainstorm", 0),
    (2, 2, "2026-Q4", 140, "Wrong grind shipped (ERR-NS-512 delay)", 0),
    (3, 4, "2026-Q4", 45, "Roastery maintenance window", 1),
    (4, 3, "2026-Q3", 60, "Inventory recount", 1),
    (5, 2, "2026-Q3", 110, "Packaging machine outage", 1),
]

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|TRUNCATE)\b",
    flags=re.IGNORECASE,
)


def ensure_db_seeded() -> None:
    """Create and seed backend/northstar.db if it does not exist yet."""
    conn = sqlite3.connect(SQL_DB_PATH)
    try:
        conn.executescript(SCHEMA_SQL)
        count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        if count == 0:
            conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", SEED_CUSTOMERS)
            conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", SEED_ORDERS)
            conn.executemany("INSERT INTO sla_incidents VALUES (?, ?, ?, ?, ?, ?)", SEED_INCIDENTS)
            conn.commit()
    finally:
        conn.close()


def _open_readonly() -> sqlite3.Connection:
    ensure_db_seeded()
    uri = f"file:{SQL_DB_PATH.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def get_schema_summary() -> str:
    return (
        "SQLite tables:\n"
        "- customers(id, name, plan ['Enterprise'|'Pro'|'Starter'], city, active [1|0])\n"
        "- orders(id, customer_id -> customers.id, sku ['MC-12OZ-WB'|'SO-12OZ-GD'|'DC-12OZ-ES'], "
        "bags, total_usd, order_date 'YYYY-MM-DD', status ['delivered'|'pending'|'refunded'])\n"
        "- sla_incidents(id, customer_id -> customers.id, quarter ['2026-Q3'|'2026-Q4'], "
        "delay_minutes, reason, resolved [1|0])"
    )


def get_tables_preview() -> list[dict[str, Any]]:
    """Return every table with row counts and sample rows (used by GET /sql/tables)."""
    conn = _open_readonly()
    try:
        tables = []
        for table_name in ("customers", "orders", "sla_incidents"):
            rows = [dict(r) for r in conn.execute(f"SELECT * FROM {table_name} LIMIT 50").fetchall()]
            tables.append({"table": table_name, "row_count": len(rows), "rows": rows})
        return tables
    finally:
        conn.close()


def validate_readonly_sql(sql: str) -> str:
    """Allow only a single SELECT or WITH query; block all mutations."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Generated SQL query is empty.")
    if ";" in cleaned:
        raise ValueError("Only a single SQL statement is allowed.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        raise ValueError("Only SELECT/WITH read-only queries are allowed.")
    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        raise ValueError("Query contains forbidden SQL keyword.")
    if not re.search(r"\bLIMIT\b", cleaned, flags=re.IGNORECASE):
        cleaned += " LIMIT 50"
    return cleaned


def run_readonly_sql(sql: str) -> dict[str, Any]:
    """Validate and execute a single read-only SQLite query."""
    safe_sql = validate_readonly_sql(sql)
    conn = _open_readonly()
    try:
        cur = conn.execute(safe_sql)
        rows = [dict(r) for r in cur.fetchall()]
        columns = [desc[0] for desc in (cur.description or [])]
        return {"sql": safe_sql, "columns": columns, "rows": rows, "row_count": len(rows), "error": None}
    finally:
        conn.close()


def _generate_sql(question: str, previous_error: str | None = None) -> str:
    err_hint = f"\nPrevious SQL failed with error: {previous_error}\nFix the query.\n" if previous_error else ""
    prompt = f"""Write ONE valid SQLite SELECT query to answer the user's question.
{get_schema_summary()}
{err_hint}
Return ONLY JSON: {{"sql": "SELECT ..."}}

Question: {question}"""

    resp = rag.generate_with_fallback(
        contents=prompt,
        gen_config=types.GenerateContentConfig(response_mime_type="application/json"),
        preferred_model=config.GEMINI_HELPER_MODEL,
    )
    parsed = rag._parse_json_response(resp.text, fallback={})
    return str(parsed.get("sql", "")).strip()


def text_to_sql_tool(question: str) -> dict[str, Any]:
    """Convert a natural-language question into safe SQLite SELECT and run it (1 self-fix retry)."""
    sql = _generate_sql(question)
    try:
        return run_readonly_sql(sql)
    except Exception as first_err:
        # One automatic repair attempt if SQLite rejects the generated query
        retry_sql = _generate_sql(question, previous_error=str(first_err))
        try:
            res = run_readonly_sql(retry_sql)
            res["retried_from_error"] = str(first_err)
            return res
        except Exception as second_err:
            return {
                "sql": retry_sql or sql,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "error": str(second_err),
            }
