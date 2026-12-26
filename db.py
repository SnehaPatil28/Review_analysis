"""
db.py – SQLite persistence layer for PayEase UPI Review Intelligence System.

Tables
------
reviews         – canonical review store (all ingested reviews)
issue_registry  – lifecycle tracking per complaint theme
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

APP_ROOT = Path(__file__).resolve().parent
DB_PATH = APP_ROOT / "data" / "payease.db"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS reviews (
    review_id           TEXT PRIMARY KEY,
    app_name            TEXT NOT NULL,
    review_date         TEXT NOT NULL,
    language            TEXT NOT NULL,
    rating              INTEGER NOT NULL,
    review_text         TEXT NOT NULL,
    app_version         TEXT NOT NULL,
    helpful_votes       INTEGER NOT NULL DEFAULT 0,
    ground_truth_theme  TEXT NOT NULL,
    predicted_theme     TEXT,
    sentiment           TEXT,
    sentiment_score     REAL,
    is_complaint        INTEGER NOT NULL DEFAULT 0,
    source              TEXT NOT NULL DEFAULT 'original'
);

CREATE TABLE IF NOT EXISTS issue_registry (
    theme               TEXT PRIMARY KEY,
    status              TEXT NOT NULL DEFAULT 'Open',
    total_complaints    INTEGER NOT NULL DEFAULT 0,
    resolved_complaints INTEGER NOT NULL DEFAULT 0,
    new_complaints      INTEGER NOT NULL DEFAULT 0,
    priority_score      REAL NOT NULL DEFAULT 0.0,
    priority_level      TEXT NOT NULL DEFAULT 'Low',
    resolved_at         TEXT,
    resolution_notes    TEXT,
    flagged_for_review  INTEGER NOT NULL DEFAULT 0,
    last_complaint_date TEXT,
    updated_at          TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


# ---------------------------------------------------------------------------
# Connection helper
# ---------------------------------------------------------------------------

def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they don't exist and seed from CSV on first run."""
    conn = get_conn()
    conn.executescript(_SCHEMA)
    conn.commit()

    # Seed from CSV if the reviews table is empty
    count = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    if count == 0:
        _seed_from_csv(conn)
    conn.close()


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def _seed_from_csv(conn: sqlite3.Connection) -> None:
    from processing import enrich_reviews

    csv_path = APP_ROOT / "data" / "payease_upi_reviews_600.csv"
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df = enrich_reviews(df, source="original")
    _bulk_insert_reviews(conn, df)
    _rebuild_issue_registry(conn)
    conn.commit()


# ---------------------------------------------------------------------------
# Review CRUD
# ---------------------------------------------------------------------------

def load_all_reviews(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query("SELECT * FROM reviews ORDER BY review_date DESC", conn)
    if df.empty:
        return df
    df["review_date"] = pd.to_datetime(df["review_date"])
    df["rating"] = pd.to_numeric(df["rating"])
    df["helpful_votes"] = pd.to_numeric(df["helpful_votes"])
    df["is_complaint"] = df["is_complaint"].astype(bool)
    return df


def _bulk_insert_reviews(conn: sqlite3.Connection, df: pd.DataFrame) -> None:
    cols = [
        "review_id", "app_name", "review_date", "language", "rating",
        "review_text", "app_version", "helpful_votes", "ground_truth_theme",
        "predicted_theme", "sentiment", "sentiment_score", "is_complaint", "source",
    ]
    rows = []
    for _, row in df.iterrows():
        rows.append(tuple(
            str(row.get(c, "")) if c in ("review_id", "app_name", "language",
                                          "review_text", "app_version",
                                          "ground_truth_theme", "source")
            else str(row["review_date"].date()) if c == "review_date"
            else int(row["rating"]) if c == "rating"
            else int(row["helpful_votes"]) if c == "helpful_votes"
            else row.get("predicted_theme") if c == "predicted_theme"
            else row.get("sentiment") if c == "sentiment"
            else float(row["sentiment_score"]) if c == "sentiment_score" and pd.notna(row.get("sentiment_score"))
            else None if c == "sentiment_score"
            else int(bool(row.get("is_complaint", False))) if c == "is_complaint"
            else row.get(c)
            for c in cols
        ))
    conn.executemany(
        f"INSERT OR IGNORE INTO reviews ({','.join(cols)}) VALUES ({','.join(['?']*len(cols))})",
        rows,
    )


def insert_new_reviews(conn: sqlite3.Connection, df: pd.DataFrame) -> tuple[int, int]:
    """Insert reviews, skip duplicates. Returns (added, duplicates)."""
    existing_ids = {
        row[0] for row in conn.execute("SELECT review_id FROM reviews").fetchall()
    }
    df_deduped = df.drop_duplicates(subset="review_id", keep="first")
    new = df_deduped[~df_deduped["review_id"].astype(str).isin(existing_ids)]
    duplicates = len(df) - len(new)
    if new.empty:
        return 0, duplicates
    _bulk_insert_reviews(conn, new)
    conn.commit()
    return len(new), duplicates


# ---------------------------------------------------------------------------
# Issue registry CRUD
# ---------------------------------------------------------------------------

def load_issue_registry(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT * FROM issue_registry ORDER BY priority_score DESC", conn
    )
    return df


def _rebuild_issue_registry(conn: sqlite3.Connection) -> None:
    """Recompute registry from reviews, preserving existing status/notes."""
    from scoring import compute_priority_scores

    reviews = load_all_reviews(conn)
    if reviews.empty:
        return

    existing = {
        row["theme"]: dict(row)
        for row in conn.execute("SELECT * FROM issue_registry").fetchall()
    }

    # Pass current statuses so the scoring algo can cap resolved issues
    issue_statuses = {theme: data.get("status", "Open") for theme, data in existing.items()}
    issue_resolved_at = {theme: data.get("resolved_at") for theme, data in existing.items()}

    scores = compute_priority_scores(reviews, issue_statuses, issue_resolved_at)

    for _, row in scores.iterrows():
        theme = row["ground_truth_theme"]
        ex = existing.get(theme, {})

        # Determine new_complaints: complaints added since last resolve
        resolved_at = ex.get("resolved_at")
        if resolved_at and ex.get("status") in ("Resolved",):
            new_since = reviews[
                (reviews["ground_truth_theme"] == theme)
                & (reviews["is_complaint"])
                & (reviews["review_date"] > pd.Timestamp(resolved_at))
            ]
            new_complaints = len(new_since)
        else:
            new_complaints = 0

        # Auto-flag resolved issues that got new complaints
        flagged = 1 if (ex.get("status") == "Resolved" and new_complaints > 0) else int(ex.get("flagged_for_review", 0))

        last_date = reviews[
            (reviews["ground_truth_theme"] == theme) & reviews["is_complaint"]
        ]["review_date"].max()
        last_date_str = str(last_date.date()) if pd.notna(last_date) else None

        conn.execute("""
            INSERT INTO issue_registry
                (theme, status, total_complaints, resolved_complaints, new_complaints,
                 priority_score, priority_level, resolved_at, resolution_notes,
                 flagged_for_review, last_complaint_date, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,datetime('now'))
            ON CONFLICT(theme) DO UPDATE SET
                total_complaints    = excluded.total_complaints,
                new_complaints      = excluded.new_complaints,
                priority_score      = excluded.priority_score,
                priority_level      = excluded.priority_level,
                flagged_for_review  = excluded.flagged_for_review,
                last_complaint_date = excluded.last_complaint_date,
                updated_at          = datetime('now')
        """, (
            theme,
            ex.get("status", "Open"),
            int(row["total_complaints"]),
            int(ex.get("resolved_complaints", 0)),
            new_complaints,
            float(row["priority_score"]),
            row["priority_level"],
            ex.get("resolved_at"),
            ex.get("resolution_notes"),
            flagged,
            last_date_str,
        ))

    conn.commit()


def rebuild_issue_registry(conn: sqlite3.Connection) -> None:
    _rebuild_issue_registry(conn)


def update_issue_status(
    conn: sqlite3.Connection,
    theme: str,
    status: str,
    notes: str = "",
) -> None:
    resolved_at = None
    if status == "Resolved":
        from datetime import date
        resolved_at = str(date.today())
        conn.execute("""
            UPDATE issue_registry
            SET status=?, resolution_notes=?, resolved_at=?,
                flagged_for_review=0, updated_at=datetime('now')
            WHERE theme=?
        """, (status, notes, resolved_at, theme))
    else:
        conn.execute("""
            UPDATE issue_registry
            SET status=?, resolution_notes=?,
                flagged_for_review=0, updated_at=datetime('now')
            WHERE theme=?
        """, (status, notes, theme))
    conn.commit()
