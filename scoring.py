"""
scoring.py – Priority scoring algorithm for the PayEase UPI Review Intelligence System.

Algorithm (normalized 0–100):
  Unresolved complaint volume  : 30%
  Recent complaint activity    : 25%
  Negative rating severity     : 20%
  Complaint growth rate        : 15%
  Issue severity (helpful votes): 10%

Resolved issues with no new complaints after resolution get a penalty
applied so their effective score drops proportionally.
"""

from __future__ import annotations

import pandas as pd

PRIORITY_WEIGHTS = {
    "unresolved_volume": 0.30,
    "recent_activity":   0.25,
    "neg_rating_pct":    0.20,
    "growth_rate":       0.15,
    "severity":          0.10,
}

PRIORITY_LEVELS = [
    (80, "Critical"),
    (60, "High"),
    (30, "Medium"),
    (0,  "Low"),
]


def _priority_level(score: float) -> str:
    for threshold, label in PRIORITY_LEVELS:
        if score >= threshold:
            return label
    return "Low"


def compute_priority_scores(
    reviews: pd.DataFrame,
    issue_statuses: dict[str, str] | None = None,
    issue_resolved_at: dict[str, str | None] | None = None,
) -> pd.DataFrame:
    """
    Compute priority scores per complaint theme.

    Parameters
    ----------
    reviews : DataFrame with all reviews (is_complaint, ground_truth_theme, etc.)
    issue_statuses : {theme: status} from issue_registry
    issue_resolved_at : {theme: resolved_at ISO string or None}

    Returns
    -------
    DataFrame with columns:
        ground_truth_theme, total_complaints, unresolved_complaints,
        one_star_reviews, neg_rating_pct, recent_7d, previous_7d,
        growth_rate, helpful_votes, priority_score, priority_level,
        score_breakdown (dict as string)
    """
    complaints = reviews.loc[reviews["is_complaint"]].copy()
    if complaints.empty:
        return pd.DataFrame()

    issue_statuses = issue_statuses or {}
    issue_resolved_at = issue_resolved_at or {}

    latest_date = complaints["review_date"].max().normalize()
    recent_start = latest_date - pd.Timedelta(days=6)
    prev_start = latest_date - pd.Timedelta(days=13)
    prev_end = recent_start - pd.Timedelta(days=1)

    ranking = complaints.groupby("ground_truth_theme").agg(
        total_complaints=("review_id", "size"),
        one_star_reviews=("rating", lambda r: int(r.eq(1).sum())),
        helpful_votes=("helpful_votes", "sum"),
    )

    # Recent vs previous period
    recent = complaints.loc[complaints["review_date"].between(recent_start, latest_date)]
    previous = complaints.loc[complaints["review_date"].between(prev_start, prev_end)]

    ranking["recent_7d"] = (
        recent.groupby("ground_truth_theme").size()
        .reindex(ranking.index, fill_value=0)
    )
    ranking["previous_7d"] = (
        previous.groupby("ground_truth_theme").size()
        .reindex(ranking.index, fill_value=0)
    )

    # Growth rate: (recent - previous) / max(previous, 1)
    ranking["growth_rate"] = (
        (ranking["recent_7d"] - ranking["previous_7d"]) / ranking["previous_7d"].clip(lower=1)
    ).clip(lower=0)

    # Negative rating percentage
    total_per_theme = reviews.groupby("ground_truth_theme")["rating"].count().reindex(ranking.index, fill_value=1)
    low_per_theme = reviews.loc[reviews["rating"] <= 2].groupby("ground_truth_theme")["rating"].count().reindex(ranking.index, fill_value=0)
    ranking["neg_rating_pct"] = low_per_theme / total_per_theme

    # Unresolved complaint count
    # For resolved issues: unresolved = complaints after resolution date
    unresolved = []
    for theme in ranking.index:
        status = issue_statuses.get(theme, "Open")
        resolved_at = issue_resolved_at.get(theme)
        if status == "Resolved" and resolved_at:
            # Complaints strictly after the resolution date (next day onwards)
            resolved_ts = pd.Timestamp(resolved_at) + pd.Timedelta(days=1)
            post = complaints.loc[
                (complaints["ground_truth_theme"] == theme)
                & (complaints["review_date"] >= resolved_ts)
            ]
            unresolved.append(len(post))
        else:
            unresolved.append(int(ranking.loc[theme, "total_complaints"]))

    ranking["unresolved_complaints"] = unresolved

    # Normalize each component to [0, 1]
    def norm(series: pd.Series) -> pd.Series:
        mx = series.max()
        return series / mx if mx > 0 else series * 0.0

    components = {
        "unresolved_volume": norm(ranking["unresolved_complaints"]),
        "recent_activity":   norm(ranking["recent_7d"]),
        "neg_rating_pct":    ranking["neg_rating_pct"],           # already 0–1
        "growth_rate":       norm(ranking["growth_rate"]),
        "severity":          norm(ranking["helpful_votes"]),
    }

    score = pd.Series(0.0, index=ranking.index)
    for key, weight in PRIORITY_WEIGHTS.items():
        score += components[key] * weight

    ranking["priority_score"] = (score * 100).round(1)

    # Apply resolved penalty: if Resolved and unresolved_complaints==0, cap at 15
    for theme in ranking.index:
        status = issue_statuses.get(theme, "Open")
        if status == "Resolved" and ranking.loc[theme, "unresolved_complaints"] == 0:
            ranking.loc[theme, "priority_score"] = min(
                ranking.loc[theme, "priority_score"], 15.0
            )

    ranking["priority_level"] = ranking["priority_score"].apply(_priority_level)

    # Score breakdown for explainability (plain floats so ast.literal_eval works)
    def breakdown(theme):
        b = {}
        for key, weight in PRIORITY_WEIGHTS.items():
            raw_val = float(components[key].get(theme, 0.0))
            b[key] = round(raw_val * weight * 100, 1)
        return str(b)

    ranking["score_breakdown"] = [breakdown(t) for t in ranking.index]

    return (
        ranking.reset_index()
        .sort_values(
            ["priority_score", "total_complaints", "one_star_reviews", "helpful_votes"],
            ascending=False,
        )
        .reset_index(drop=True)
    )


def build_explainer_text(row: pd.Series) -> str:
    """Human-readable explanation of a priority score."""
    parts = []
    try:
        import ast
        bd = ast.literal_eval(row.get("score_breakdown", "{}"))
        order = [
            ("unresolved_volume", "unresolved complaint volume"),
            ("recent_activity",   "recent complaint activity"),
            ("neg_rating_pct",    "negative rating severity"),
            ("growth_rate",       "complaint growth rate"),
            ("severity",          "issue severity (helpful votes)"),
        ]
        for key, label in order:
            val = bd.get(key, 0)
            if val > 0:
                parts.append(f"{label} +{val:.1f}pts")
    except Exception:
        pass
    return " · ".join(parts) if parts else "Score based on combined complaint metrics."
