"""
processing.py – Data validation, enrichment (sentiment + classification),
and upload helpers for the PayEase UPI Review Intelligence System.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import pandas as pd

APP_ROOT = Path(__file__).resolve().parent

REQUIRED_COLUMNS = (
    "review_id",
    "app_name",
    "review_date",
    "language",
    "rating",
    "review_text",
    "app_version",
    "helpful_votes",
    "ground_truth_theme",
)

POSITIVE_THEME = "Positive Experience & Rewards"

KNOWN_THEMES = [
    "App Crashes & Freezing",
    "Customer Support Unresponsive",
    "Login & OTP Failures",
    "Payment & Refund Delays",
    "Positive Experience & Rewards",
    "UI Clutter & Battery Drain",
]

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Validate structure and types. Raises ValueError on bad data."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))

    df = df.loc[:, REQUIRED_COLUMNS].copy()

    for col in ("review_id", "app_name", "language", "review_text",
                "app_version", "ground_truth_theme"):
        df[col] = df[col].astype("string").str.strip()

    if df["review_id"].isna().any() or df["review_id"].eq("").any():
        raise ValueError("Every review must have a non-empty review_id.")

    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")
    if df["review_date"].isna().any():
        raise ValueError("Every review_date must be a valid date.")

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    if df["rating"].isna().any() or not df["rating"].between(1, 5).all():
        raise ValueError("Ratings must be numeric values from 1 to 5.")

    df["helpful_votes"] = pd.to_numeric(df["helpful_votes"], errors="coerce")
    if (
        df["helpful_votes"].isna().any()
        or (df["helpful_votes"] < 0).any()
        or (df["helpful_votes"] % 1 != 0).any()
    ):
        raise ValueError("helpful_votes must contain non-negative whole numbers.")

    return df


# ---------------------------------------------------------------------------
# Sentiment analysis
# ---------------------------------------------------------------------------

_vader = None


def _get_vader():
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
    return _vader


def predict_sentiment(texts: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Returns (sentiment_label, sentiment_score) for a Series of texts.
    Labels: Positive / Negative / Neutral
    Score: VADER compound (-1 to +1)
    """
    analyzer = _get_vader()
    scores = texts.fillna("").apply(lambda t: analyzer.polarity_scores(str(t))["compound"])
    labels = scores.apply(
        lambda c: "Positive" if c >= 0.05 else ("Negative" if c <= -0.05 else "Neutral")
    )
    return labels, scores


# ---------------------------------------------------------------------------
# Theme classification
# ---------------------------------------------------------------------------

_classifier = None
_classifier_loaded = False


def _get_classifier():
    global _classifier, _classifier_loaded
    if not _classifier_loaded:
        _classifier_loaded = True
        model_path = APP_ROOT / "Model" / "review_theme_model.pkl"
        if model_path.exists():
            try:
                import joblib
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _classifier = joblib.load(model_path)
            except Exception:
                _classifier = None
    return _classifier


def predict_themes(texts: pd.Series) -> pd.Series:
    """
    Predict complaint theme from review text.
    Falls back to 'Unknown / Other' when the classifier is unavailable
    or the text looks too ambiguous.
    """
    clf = _get_classifier()
    if clf is None:
        return pd.Series(["Unknown / Other"] * len(texts), index=texts.index)

    try:
        preds = clf.predict(texts.fillna("").astype(str))
        return pd.Series(preds, index=texts.index)
    except Exception:
        return pd.Series(["Unknown / Other"] * len(texts), index=texts.index)


# ---------------------------------------------------------------------------
# Full enrichment pipeline
# ---------------------------------------------------------------------------

def enrich_reviews(df: pd.DataFrame, source: str = "uploaded") -> pd.DataFrame:
    """
    Run validation → sentiment → classification → derive flags.
    Returns enriched DataFrame ready for DB insertion.
    """
    df = validate_reviews(df)

    # Sentiment
    df["sentiment"], df["sentiment_score"] = predict_sentiment(df["review_text"])

    # Theme prediction (always run, stored separately from ground_truth_theme)
    df["predicted_theme"] = predict_themes(df["review_text"])

    # is_complaint: based on ground_truth_theme
    df["is_complaint"] = ~df["ground_truth_theme"].str.casefold().eq(
        POSITIVE_THEME.casefold()
    )

    df["source"] = source
    return df


# ---------------------------------------------------------------------------
# Upload processing with detailed report
# ---------------------------------------------------------------------------

def process_upload(
    uploaded_bytes,
    conn,
) -> dict:
    """
    Full upload pipeline.
    Returns a report dict with keys:
        added, duplicates, rejected, error, preview_df, enriched_df
    """
    report = {
        "added": 0,
        "duplicates": 0,
        "rejected": 0,
        "error": None,
        "preview_df": None,
        "enriched_df": None,
    }

    try:
        raw = pd.read_csv(uploaded_bytes, encoding="utf-8-sig")
    except Exception as exc:
        report["error"] = f"Could not parse CSV: {exc}"
        return report

    report["preview_df"] = raw.head(10)

    try:
        enriched = enrich_reviews(raw.copy(), source="uploaded")
    except ValueError as exc:
        report["error"] = str(exc)
        return report

    report["enriched_df"] = enriched

    from db import insert_new_reviews, rebuild_issue_registry
    added, dupes = insert_new_reviews(conn, enriched)
    report["added"] = added
    report["duplicates"] = dupes

    if added > 0:
        rebuild_issue_registry(conn)

    return report
