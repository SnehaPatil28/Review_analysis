"""
insights.py – AI-generated insights derived from actual review data.

Each insight is computed from real metrics, not hardcoded strings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd


@dataclass
class Insight:
    observation: str
    statistic: str
    category: str
    severity: str          # Critical / High / Medium / Low
    recommendation: str


def generate_insights(
    reviews: pd.DataFrame,
    issue_registry: pd.DataFrame,
) -> List[Insight]:
    """Generate data-driven insights from the full review dataset."""
    insights: List[Insight] = []

    if reviews.empty:
        return insights

    complaints = reviews.loc[reviews["is_complaint"]].copy()
    latest = reviews["review_date"].max()
    cutoff_7d = latest - pd.Timedelta(days=7)
    cutoff_30d = latest - pd.Timedelta(days=30)

    # ── 1. Rising complaint themes ──────────────────────────────────────────
    if not complaints.empty:
        recent = complaints.loc[complaints["review_date"] >= cutoff_7d]
        prev   = complaints.loc[
            (complaints["review_date"] >= cutoff_7d - pd.Timedelta(days=7))
            & (complaints["review_date"] < cutoff_7d)
        ]
        for theme in complaints["ground_truth_theme"].unique():
            r = len(recent[recent["ground_truth_theme"] == theme])
            p = len(prev[prev["ground_truth_theme"] == theme])
            if r > 0 and p > 0:
                growth = (r - p) / p * 100
                if growth >= 50:
                    sev = "Critical" if growth >= 100 else "High"
                    insights.append(Insight(
                        observation=f'"{theme}" complaints are rising sharply.',
                        statistic=f"{r} complaints in the last 7 days vs {p} the week before (+{growth:.0f}%).",
                        category=theme,
                        severity=sev,
                        recommendation=f"Investigate recent changes that may have worsened {theme}.",
                    ))
            elif r > 0 and p == 0:
                insights.append(Insight(
                    observation=f'New complaints appearing for "{theme}" after a quiet period.',
                    statistic=f"{r} complaints in the last 7 days, 0 the previous week.",
                    category=theme,
                    severity="High",
                    recommendation=f"Review recent app updates for regressions related to {theme}.",
                ))

    # ── 2. Resolved issue re-emerging ──────────────────────────────────────
    if not issue_registry.empty:
        flagged = issue_registry[
            (issue_registry["status"] == "Resolved")
            & (issue_registry["flagged_for_review"].astype(int) == 1)
        ]
        for _, row in flagged.iterrows():
            new_c = int(row.get("new_complaints", 0))
            insights.append(Insight(
                observation=f'Previously resolved issue "{row["theme"]}" is re-emerging.',
                statistic=f"{new_c} new complaint(s) since resolution.",
                category=row["theme"],
                severity="High",
                recommendation=f'Reopen and investigate "{row["theme"]}" — the fix may not have held.',
            ))

    # ── 3. Negative sentiment spike ─────────────────────────────────────────
    if "sentiment" in reviews.columns:
        recent_reviews = reviews.loc[reviews["review_date"] >= cutoff_7d]
        if len(recent_reviews) >= 10:
            neg_pct = (recent_reviews["sentiment"] == "Negative").sum() / len(recent_reviews) * 100
            overall_neg = (reviews["sentiment"] == "Negative").sum() / len(reviews) * 100
            if neg_pct > overall_neg * 1.3 and neg_pct > 40:
                insights.append(Insight(
                    observation="Negative sentiment is higher than usual this week.",
                    statistic=f"{neg_pct:.0f}% of recent reviews are negative vs {overall_neg:.0f}% historically.",
                    category="Sentiment",
                    severity="High",
                    recommendation="Investigate what changed recently — look at version-specific reviews.",
                ))

    # ── 4. Version-associated complaint spike ───────────────────────────────
    if not complaints.empty and "app_version" in complaints.columns:
        recent_comp = complaints.loc[complaints["review_date"] >= cutoff_30d]
        if not recent_comp.empty:
            ver_counts = recent_comp.groupby("app_version").size()
            if len(ver_counts) >= 2:
                top_ver = ver_counts.idxmax()
                top_count = ver_counts.max()
                total_recent = len(recent_comp)
                pct = top_count / total_recent * 100
                if pct > 50:
                    insights.append(Insight(
                        observation=f"Version {top_ver} is associated with the majority of recent complaints.",
                        statistic=f"{top_count} of {total_recent} complaints in the last 30 days come from v{top_ver} ({pct:.0f}%).",
                        category="App Version",
                        severity="High",
                        recommendation=f"Review changes introduced in v{top_ver}. Consider a hotfix or rollback.",
                    ))

    # ── 5. High-impact negative reviews ─────────────────────────────────────
    if "helpful_votes" in reviews.columns and "sentiment" in reviews.columns:
        high_impact = reviews.loc[
            (reviews["sentiment"] == "Negative")
            & (reviews["helpful_votes"] >= 5)
        ]
        if len(high_impact) >= 3:
            top_theme = (
                high_impact.loc[high_impact["is_complaint"], "ground_truth_theme"]
                .value_counts().idxmax()
                if high_impact["is_complaint"].any() else "General"
            )
            insights.append(Insight(
                observation=f"Negative reviews with high helpful votes are amplifying '{top_theme}'.",
                statistic=f"{len(high_impact)} negative reviews each have 5+ helpful votes.",
                category=top_theme,
                severity="Medium",
                recommendation="Address the most-upvoted complaints first — they represent broad user pain points.",
            ))

    # ── 6. Low average rating ───────────────────────────────────────────────
    avg = reviews["rating"].mean()
    recent_avg = reviews.loc[reviews["review_date"] >= cutoff_30d, "rating"].mean()
    if pd.notna(recent_avg) and pd.notna(avg) and recent_avg < avg - 0.3:
        insights.append(Insight(
            observation="Average rating has dropped over the last 30 days.",
            statistic=f"Recent average: {recent_avg:.2f} vs all-time average: {avg:.2f}.",
            category="Rating",
            severity="Medium",
            recommendation="Investigate complaint categories that have grown recently.",
        ))

    # ── 7. Critical open issues ─────────────────────────────────────────────
    if not issue_registry.empty:
        critical = issue_registry[
            (issue_registry["priority_level"] == "Critical")
            & (issue_registry["status"].isin(["Open", "In Progress"]))
        ]
        for _, row in critical.iterrows():
            insights.append(Insight(
                observation=f'"{row["theme"]}" is a critical unresolved issue.',
                statistic=f"Priority score: {row['priority_score']:.0f}/100 with {row['total_complaints']} total complaints.",
                category=row["theme"],
                severity="Critical",
                recommendation=f'Escalate "{row["theme"]}" immediately and assign a team to investigate.',
            ))

    # ── 8. Resolution rate ──────────────────────────────────────────────────
    if not issue_registry.empty:
        total_issues = len(issue_registry)
        resolved_count = (issue_registry["status"] == "Resolved").sum()
        if total_issues > 0:
            res_rate = resolved_count / total_issues * 100
            if res_rate < 25:
                insights.append(Insight(
                    observation="Issue resolution rate is low.",
                    statistic=f"Only {resolved_count} of {total_issues} identified issues have been resolved ({res_rate:.0f}%).",
                    category="Operations",
                    severity="Medium",
                    recommendation="Set resolution targets and assign ownership for each open issue.",
                ))

    # Deduplicate by observation text, limit to 10
    seen = set()
    unique: List[Insight] = []
    for ins in insights:
        key = ins.observation[:60]
        if key not in seen:
            seen.add(key)
            unique.append(ins)
    return unique[:10]
