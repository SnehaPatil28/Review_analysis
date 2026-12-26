"""
app.py – PayEase UPI · App Review Intelligence & Issue Management System

Architecture
------------
  db.py          → SQLite persistence (reviews + issue_registry)
  processing.py  → Validation, sentiment (VADER), theme classification
  scoring.py     → Priority algorithm (0–100, 5-factor weighted)
  insights.py    → Data-driven AI-generated observations
  app.py         → Streamlit UI (this file)
"""

from __future__ import annotations

import ast

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from db import (
    get_conn,
    init_db,
    load_all_reviews,
    load_issue_registry,
    rebuild_issue_registry,
    update_issue_status,
)
from insights import generate_insights
from processing import POSITIVE_THEME, process_upload
from scoring import PRIORITY_LEVELS, build_explainer_text, compute_priority_scores

# ── Constants ──────────────────────────────────────────────────────────────────
LANGUAGE_ORDER = ("English", "Hindi", "Hinglish")
RATING_COLORS = {1: "#ef4444", 2: "#fb923c", 3: "#fbbf24", 4: "#4ade80", 5: "#22c55e"}
SENTIMENT_COLORS = {"Positive": "#22c55e", "Neutral": "#fbbf24", "Negative": "#ef4444"}
LEVEL_COLORS = {
    "Critical": "#ef4444",
    "High":     "#f97316",
    "Medium":   "#fbbf24",
    "Low":      "#22c55e",
}
STATUS_COLORS = {
    "Open":        "#ef4444",
    "In Progress": "#f97316",
    "Resolved":    "#22c55e",
    "Reopened":    "#a855f7",
}

# ── Helpers ────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_db_conn():
    init_db()
    return get_conn()


def _clear_review_cache():
    st.cache_data.clear()


@st.cache_data(ttl=0)
def _load_reviews_cached(_cache_key: int) -> pd.DataFrame:
    conn = get_db_conn()
    return load_all_reviews(conn)


@st.cache_data(ttl=0)
def _load_registry_cached(_cache_key: int) -> pd.DataFrame:
    conn = get_db_conn()
    return load_issue_registry(conn)


def get_cache_key() -> int:
    return st.session_state.get("data_version", 0)


def bump_cache() -> None:
    st.session_state["data_version"] = get_cache_key() + 1


def filtered_reviews(
    reviews: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    languages: list[str],
    versions: list[str],
    sentiments: list[str] | None = None,
    ratings: list[int] | None = None,
    themes: list[str] | None = None,
) -> pd.DataFrame:
    mask = reviews["review_date"].between(start_date, end_date)
    if languages:
        mask &= reviews["language"].isin(languages)
    if versions:
        mask &= reviews["app_version"].isin(versions)
    if sentiments and "sentiment" in reviews.columns:
        mask &= reviews["sentiment"].isin(sentiments)
    if ratings:
        mask &= reviews["rating"].isin(ratings)
    if themes:
        mask &= reviews["ground_truth_theme"].isin(themes)
    return reviews.loc[mask].copy()


# ── Chart builders ─────────────────────────────────────────────────────────────

def rating_donut(df: pd.DataFrame) -> go.Figure:
    counts = df["rating"].value_counts().sort_index()
    colors = [RATING_COLORS[r] for r in counts.index]
    labels = [f"{r} Star{'s' if r > 1 else ''}" for r in counts.index]
    fig = go.Figure(go.Pie(
        labels=labels, values=counts.values, hole=0.6,
        marker_colors=colors, textinfo="percent",
        hovertemplate="%{label}: %{value} reviews<extra></extra>", sort=False,
    ))
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="v", x=1.02, y=0.5, font=dict(size=12)),
        margin=dict(l=0, r=10, t=10, b=10), height=220,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        annotations=[dict(text="Ratings", x=0.5, y=0.5, font_size=14,
                          showarrow=False, font_color="#64748b")],
    )
    return fig


def sentiment_donut(df: pd.DataFrame) -> go.Figure:
    if "sentiment" not in df.columns or df["sentiment"].isna().all():
        return go.Figure()
    counts = df["sentiment"].value_counts()
    colors = [SENTIMENT_COLORS.get(s, "#94a3b8") for s in counts.index]
    fig = go.Figure(go.Pie(
        labels=counts.index.tolist(), values=counts.values, hole=0.6,
        marker_colors=colors, textinfo="percent",
        hovertemplate="%{label}: %{value} reviews<extra></extra>", sort=False,
    ))
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="v", x=1.02, y=0.5, font=dict(size=12)),
        margin=dict(l=0, r=10, t=10, b=10), height=220,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        annotations=[dict(text="Sentiment", x=0.5, y=0.5, font_size=13,
                          showarrow=False, font_color="#64748b")],
    )
    return fig


def priority_bar_chart(ranking: pd.DataFrame) -> go.Figure:
    top = ranking.head(6).iloc[::-1].copy()
    colors = [LEVEL_COLORS.get(lvl, "#2563eb") for lvl in top["priority_level"]]
    fig = go.Figure(go.Bar(
        x=top["priority_score"], y=top["ground_truth_theme"],
        orientation="h", marker_color=colors, marker_opacity=0.9,
        text=top["priority_score"].apply(lambda v: f"{v:.0f}"),
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Priority: %{x:.1f}/100<extra></extra>",
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 115], showgrid=False, showticklabels=False, title=""),
        yaxis=dict(tickfont=dict(size=11), tickcolor="#e5e7eb"),
        margin=dict(l=0, r=50, t=10, b=10),
        height=max(200, len(top) * 50),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def complaint_trend_chart(complaint_df: pd.DataFrame) -> go.Figure:
    if complaint_df.empty:
        return go.Figure()
    trend = complaint_df.copy()
    trend["week"] = trend["review_date"].dt.to_period("W-SUN").dt.start_time
    trend = (
        trend.groupby(["week", "ground_truth_theme"]).size()
        .rename("complaints").reset_index()
    )
    fig = px.line(
        trend, x="week", y="complaints", color="ground_truth_theme", markers=True,
        labels={"week": "", "complaints": "Complaints", "ground_truth_theme": "Issue"},
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    fig.update_traces(line_width=2.5, marker_size=7)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=-0.55,
                    xanchor="left", x=0, title_text="", font=dict(size=11)),
        margin=dict(l=0, r=0, t=10, b=10), height=300,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f8fafc",
        xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#e2e8f0"),
        hovermode="x unified",
    )
    return fig


def volume_trend_chart(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return go.Figure()
    df2 = df.copy()
    df2["week"] = df2["review_date"].dt.to_period("W-SUN").dt.start_time
    weekly = df2.groupby("week").size().rename("count").reset_index()
    fig = px.bar(weekly, x="week", y="count",
                 labels={"week": "", "count": "Reviews"},
                 color_discrete_sequence=["#2563eb"])
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=10), height=220,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f8fafc",
        xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#e2e8f0"),
    )
    return fig


def version_chart(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return go.Figure()
    agg = df.groupby("app_version").agg(
        reviews=("review_id", "count"),
        avg_rating=("rating", "mean"),
        neg_pct=("rating", lambda r: (r <= 2).sum() / len(r) * 100),
    ).reset_index().sort_values("app_version")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=agg["app_version"], y=agg["reviews"],
        name="Reviews", marker_color="#2563eb", opacity=0.7,
        yaxis="y",
    ))
    fig.add_trace(go.Scatter(
        x=agg["app_version"], y=agg["avg_rating"],
        name="Avg Rating", mode="lines+markers",
        marker_color="#f97316", yaxis="y2",
    ))
    fig.update_layout(
        yaxis=dict(title="Reviews", showgrid=False),
        yaxis2=dict(title="Avg Rating", overlaying="y", side="right",
                    range=[0, 5.5], showgrid=False),
        legend=dict(orientation="h", y=-0.25),
        margin=dict(l=0, r=0, t=10, b=10), height=260,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f8fafc",
        xaxis=dict(showgrid=False),
    )
    return fig


def sentiment_trend_chart(df: pd.DataFrame) -> go.Figure:
    if "sentiment" not in df.columns or df.empty:
        return go.Figure()
    df2 = df.copy()
    df2["week"] = df2["review_date"].dt.to_period("W-SUN").dt.start_time
    trend = (
        df2.groupby(["week", "sentiment"]).size()
        .rename("count").reset_index()
    )
    color_map = {k: v for k, v in SENTIMENT_COLORS.items()}
    fig = px.line(
        trend, x="week", y="count", color="sentiment", markers=True,
        color_discrete_map=color_map,
        labels={"week": "", "count": "Reviews", "sentiment": "Sentiment"},
    )
    fig.update_traces(line_width=2.5, marker_size=7)
    fig.update_layout(
        legend=dict(orientation="h", y=-0.3),
        margin=dict(l=0, r=0, t=10, b=10), height=260,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f8fafc",
        xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#e2e8f0"),
        hovermode="x unified",
    )
    return fig


# ── Sections ───────────────────────────────────────────────────────────────────

def section_kpis(filtered: pd.DataFrame, registry: pd.DataFrame) -> None:
    complaints = filtered.loc[filtered["is_complaint"]]
    positive = filtered.loc[~filtered["is_complaint"]]
    avg_rating = filtered["rating"].mean()
    neg_sent = (filtered["sentiment"] == "Negative").sum() if "sentiment" in filtered.columns else 0
    pos_sent = (filtered["sentiment"] == "Positive").sum() if "sentiment" in filtered.columns else 0

    resolved_count = int((registry["status"] == "Resolved").sum()) if not registry.empty else 0
    total_issues = len(registry) if not registry.empty else 0
    critical_open = int((
        (registry["status"].isin(["Open", "In Progress"])) &
        (registry["priority_level"] == "Critical")
    ).sum()) if not registry.empty else 0
    unresolved_complaints = int(registry["total_complaints"].sum() - registry["resolved_complaints"].sum()) if not registry.empty else len(complaints)
    res_rate = resolved_count / total_issues * 100 if total_issues > 0 else 0

    st.markdown("---")
    r1 = st.columns(5)
    r1[0].metric("📋 Total Reviews", f"{len(filtered):,}", help="All reviews matching your current filters")
    r1[1].metric("🚨 Complaints", f"{len(complaints):,}", help="Reviews not tagged as positive")
    r1[2].metric("😊 Positive", f"{len(positive):,}", help="Reviews tagged as a positive experience")
    r1[3].metric("⭐ Avg. Rating", f"{avg_rating:.2f} / 5" if pd.notna(avg_rating) else "—", help="Mean star rating across filtered reviews")
    r1[4].metric("🔥 Critical Issues", str(critical_open), help="Open or In-Progress issues with Critical priority")

    r2 = st.columns(5)
    r2[0].metric("😠 Negative Sentiment", f"{neg_sent:,}", help="Reviews classified as negative by sentiment analysis")
    r2[1].metric("🙂 Positive Sentiment", f"{pos_sent:,}", help="Reviews classified as positive by sentiment analysis")
    r2[2].metric("✅ Resolved Issues", f"{resolved_count}/{total_issues}", help="Issues marked as resolved out of all identified issues")
    r2[3].metric("📉 Unresolved Complaints", f"{unresolved_complaints:,}", help="Complaints from open or in-progress issues")
    r2[4].metric("📊 Resolution Rate", f"{res_rate:.0f}%", help="Percentage of identified issues that have been resolved")
    st.markdown("---")


def section_overview(filtered: pd.DataFrame, ranking: pd.DataFrame) -> None:
    st.markdown("## 📊 Overview")
    st.caption("How reviews are distributed across ratings, sentiment, and complaint categories.")

    col_donut, col_sent, col_bar = st.columns([1, 1, 1.6], gap="large")

    with col_donut:
        st.markdown("**Star Rating Breakdown**")
        st.plotly_chart(rating_donut(filtered), width="stretch",
                        config={"displayModeBar": False})
        low_pct  = filtered["rating"].le(2).sum() / max(len(filtered), 1) * 100
        high_pct = filtered["rating"].ge(4).sum() / max(len(filtered), 1) * 100
        if low_pct > 60:
            st.warning(f"⚠️ **{low_pct:.0f}%** of users gave 1–2 stars.")
        elif high_pct > 60:
            st.success(f"✅ **{high_pct:.0f}%** of users gave 4–5 stars.")
        else:
            st.info(f"Mixed: **{low_pct:.0f}%** low, **{high_pct:.0f}%** high.")

    with col_sent:
        st.markdown("**Sentiment Distribution**")
        if "sentiment" in filtered.columns:
            st.plotly_chart(sentiment_donut(filtered), width="stretch",
                            config={"displayModeBar": False})
            neg_pct = (filtered["sentiment"] == "Negative").sum() / max(len(filtered), 1) * 100
            st.caption(f"Negative reviews account for **{neg_pct:.0f}%** of this selection.")
        else:
            st.info("Sentiment data not available.")

    with col_bar:
        st.markdown("**Issues Ranked by Priority**")
        st.caption("Bar color: 🔴 Critical · 🟠 High · 🟡 Medium · 🟢 Low")
        if ranking.empty:
            st.info("No complaint themes match the selected filters.")
        else:
            st.plotly_chart(priority_bar_chart(ranking), width="stretch",
                            config={"displayModeBar": False})


def section_priority_table(ranking: pd.DataFrame, registry: pd.DataFrame) -> None:
    st.markdown("## 🚨 Issues Ranked by Priority")
    st.caption(
        "Priority score (0–100) is based on: unresolved volume (30%), "
        "recent activity (25%), negative rating severity (20%), "
        "complaint growth rate (15%), helpful vote severity (10%). "
        "Resolved issues with no new complaints are capped at 15."
    )

    if ranking.empty:
        st.info("No complaint themes match the selected filters.")
        return

    # Merge with registry for status
    display = ranking.copy()
    if not registry.empty:
        status_map = registry.set_index("theme")["status"].to_dict()
        display["status"] = display["ground_truth_theme"].map(status_map).fillna("Open")
    else:
        display["status"] = "Open"

    display["priority_level_badge"] = display["priority_level"]
    display.insert(0, "Rank", range(1, len(display) + 1))

    st.dataframe(
        display[[
            "Rank", "ground_truth_theme", "status", "priority_level",
            "priority_score", "total_complaints", "unresolved_complaints",
            "one_star_reviews", "recent_7d", "growth_rate", "helpful_votes",
        ]].rename(columns={
            "ground_truth_theme": "Issue",
            "status": "Status",
            "priority_level": "Level",
            "priority_score": "Score",
            "total_complaints": "Total",
            "unresolved_complaints": "Unresolved",
            "one_star_reviews": "1★",
            "recent_7d": "Last 7d",
            "growth_rate": "Growth",
            "helpful_votes": "Helpful Votes",
        }).style.format({
            "Score": "{:.1f}",
            "Growth": "{:.0%}",
        }),
        width="stretch",
        hide_index=True,
        height=min(400, (len(display) + 1) * 46),
    )

    # Explain top issue
    top = display.iloc[0]
    explain = build_explainer_text(top)
    st.markdown(
        f'<div class="insight-box">'
        f'💡 <strong>Why "{top["ground_truth_theme"]}" scores {top["priority_score"]:.0f}/100:</strong> '
        f'{explain}'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_issue_management(registry: pd.DataFrame) -> None:
    st.markdown("## 🛠️ Issue Management")
    st.caption(
        "Change issue status, add resolution notes, reopen flagged issues. "
        "Historical complaint data is preserved regardless of status."
    )

    if registry.empty:
        st.info("No issues found in the registry yet.")
        return

    conn = get_db_conn()

    # Flagged for review callout
    flagged = registry[
        (registry["status"] == "Resolved")
        & (registry["flagged_for_review"].astype(int) == 1)
    ]
    if not flagged.empty:
        st.warning(
            f"⚠️ **{len(flagged)} previously resolved issue(s) have new complaints** "
            "and may need to be reopened."
        )

    # Status filter tabs
    tab_all, tab_open, tab_progress, tab_resolved, tab_reopened = st.tabs(
        ["All Issues", "Open", "In Progress", "Resolved", "Reopened"]
    )

    def render_registry_table(df: pd.DataFrame, tab_key: str = "") -> None:
        if df.empty:
            st.info("No issues in this category.")
            return

        for _, row in df.iterrows():
            theme = str(row["theme"])
            status = str(row["status"])
            level = str(row["priority_level"]) if "priority_level" in row.index else "—"
            score = float(row["priority_score"]) if "priority_score" in row.index else 0.0
            total = int(row["total_complaints"])
            unresolved = int(row.get("unresolved_complaints", total) if "unresolved_complaints" in row.index else total)
            resolved_c = int(row["resolved_complaints"])
            new_c = int(row.get("new_complaints", 0))
            notes = str(row["resolution_notes"] or "")
            resolved_at = row.get("resolved_at", "")
            flagged_flag = int(row.get("flagged_for_review", 0))
            last_date = row.get("last_complaint_date", "")

            level_color = LEVEL_COLORS.get(level, "#6b7280")
            status_color = STATUS_COLORS.get(status, "#6b7280")

            with st.expander(
                f"{'🔴' if flagged_flag else ''} **{theme}** "
                f"| {status} | {level} | Score: {score:.0f}",
                expanded=False,
            ):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Complaints", total)
                c2.metric("Unresolved", unresolved)
                c3.metric("Resolved", resolved_c)
                c4.metric("New (since resolve)", new_c if status == "Resolved" else "—")

                if last_date:
                    st.caption(f"Last complaint: {last_date}")
                if resolved_at:
                    st.caption(f"Resolved on: {resolved_at}")
                if notes:
                    st.caption(f"📝 Notes: {notes}")

                if flagged_flag:
                    st.error(
                        f"⚠️ **{new_c} new complaint(s)** appeared after this issue was resolved. "
                        "Consider reopening."
                    )

                # Status update form — key includes tab_key to avoid duplicate element keys
                with st.form(f"status_form_{tab_key}_{theme.replace(' ', '_')}"):
                    new_status = st.selectbox(
                        "Change status",
                        ["Open", "In Progress", "Resolved", "Reopened"],
                        index=["Open", "In Progress", "Resolved", "Reopened"].index(status)
                              if status in ["Open", "In Progress", "Resolved", "Reopened"] else 0,
                        key=f"sel_{tab_key}_{theme}",
                    )
                    new_notes = st.text_area(
                        "Resolution notes (optional)", value=notes,
                        key=f"notes_{tab_key}_{theme}", height=80,
                    )
                    if st.form_submit_button("💾 Save", width="stretch"):
                        update_issue_status(conn, theme, new_status, new_notes)
                        rebuild_issue_registry(conn)
                        bump_cache()
                        st.success(f"Status updated to **{new_status}**.")
                        st.rerun()

    with tab_all:
        render_registry_table(registry, "all")
    with tab_open:
        render_registry_table(registry[registry["status"] == "Open"], "open")
    with tab_progress:
        render_registry_table(registry[registry["status"] == "In Progress"], "progress")
    with tab_resolved:
        render_registry_table(registry[registry["status"] == "Resolved"], "resolved")
    with tab_reopened:
        render_registry_table(registry[registry["status"] == "Reopened"], "reopened")


def section_trends(filtered: pd.DataFrame) -> None:
    st.markdown("## 📈 Trends Over Time")
    complaints = filtered.loc[filtered["is_complaint"]]

    t1, t2, t3 = st.tabs(["Complaint Trends", "Review Volume", "Sentiment Trends"])
    with t1:
        st.caption("Each line = one complaint category. Rising = getting worse.")
        if complaints.empty:
            st.info("No complaint data for selected filters.")
        else:
            st.plotly_chart(complaint_trend_chart(complaints),
                            width="stretch", config={"displayModeBar": False})
    with t2:
        st.caption("Weekly total review volume.")
        st.plotly_chart(volume_trend_chart(filtered),
                        width="stretch", config={"displayModeBar": False})
    with t3:
        st.caption("How positive / neutral / negative sentiment changes weekly.")
        if "sentiment" in filtered.columns:
            st.plotly_chart(sentiment_trend_chart(filtered),
                            width="stretch", config={"displayModeBar": False})
        else:
            st.info("Sentiment data not available.")


def section_version_analysis(reviews: pd.DataFrame) -> None:
    st.markdown("## 📦 App Version Analysis")
    st.caption(
        "Review volume and average rating per version. "
        "Correlation between a version and complaints does not prove causation."
    )
    if reviews.empty:
        st.info("No data available.")
        return

    st.plotly_chart(version_chart(reviews), width="stretch",
                    config={"displayModeBar": False})

    # Per-version table
    agg = reviews.groupby("app_version").agg(
        reviews=("review_id", "count"),
        avg_rating=("rating", "mean"),
        neg_pct=("rating", lambda r: (r <= 2).sum() / len(r) * 100),
        complaints=("is_complaint", "sum"),
    ).reset_index().sort_values("app_version")
    complaints_df = reviews.loc[reviews["is_complaint"]]
    if not complaints_df.empty:
        top_issue_per_ver = (
            complaints_df.groupby(["app_version", "ground_truth_theme"])
            .size().reset_index(name="cnt")
            .sort_values("cnt", ascending=False)
            .drop_duplicates("app_version")[["app_version", "ground_truth_theme"]]
            .rename(columns={"ground_truth_theme": "Top Issue"})
        )
        agg = agg.merge(top_issue_per_ver, on="app_version", how="left")
    agg = agg.rename(columns={
        "app_version": "Version", "reviews": "Reviews",
        "avg_rating": "Avg Rating", "neg_pct": "Neg %",
        "complaints": "Complaints",
    })
    st.dataframe(
        agg.style.format({"Avg Rating": "{:.2f}", "Neg %": "{:.0f}%"}),
        width="stretch", hide_index=True,
    )


def section_insights(filtered: pd.DataFrame, registry: pd.DataFrame) -> None:
    st.markdown("## 🤖 AI-Generated Insights")
    st.caption(
        "Observations computed from real data. No hardcoded statements — "
        "each insight is derived from actual metrics."
    )

    insights = generate_insights(filtered, registry)
    if not insights:
        st.info("Not enough data to generate insights yet. Upload more reviews or widen your filters.")
        return

    sev_icon = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}
    for ins in insights:
        icon = sev_icon.get(ins.severity, "ℹ️")
        with st.expander(f"{icon} {ins.observation}", expanded=ins.severity in ("Critical", "High")):
            st.markdown(f"**📊 Data:** {ins.statistic}")
            st.markdown(f"**🏷️ Category:** {ins.category} &nbsp;|&nbsp; **Severity:** {ins.severity}")
            st.markdown(f"**✅ Recommendation:** {ins.recommendation}")


def section_review_explorer(reviews: pd.DataFrame, language_options: list[str]) -> None:
    st.markdown("## 💬 Review Explorer")
    st.caption("Search, filter, and read actual user reviews.")

    with st.expander("🔍 Explorer Filters", expanded=False):
        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            exp_ratings = st.multiselect(
                "Rating", options=[1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5],
                key="exp_ratings",
            )
            exp_langs = st.multiselect(
                "Language", options=language_options, default=language_options,
                key="exp_langs",
            )
        with ec2:
            sent_opts = ["Positive", "Neutral", "Negative"]
            exp_sents = st.multiselect(
                "Sentiment", options=sent_opts, default=sent_opts, key="exp_sents",
            )
            theme_opts = sorted(reviews["ground_truth_theme"].dropna().unique().tolist())
            exp_themes = st.multiselect(
                "Issue category", options=theme_opts, default=theme_opts,
                key="exp_themes",
            )
        with ec3:
            keyword = st.text_input("Keyword search", key="exp_keyword")
            exp_versions = st.multiselect(
                "App version",
                options=sorted(reviews["app_version"].dropna().unique().tolist()),
                default=sorted(reviews["app_version"].dropna().unique().tolist()),
                key="exp_versions",
            )

    subset = reviews.copy()
    if exp_ratings:
        subset = subset[subset["rating"].isin(exp_ratings)]
    if exp_langs:
        subset = subset[subset["language"].isin(exp_langs)]
    if "sentiment" in subset.columns and exp_sents:
        subset = subset[subset["sentiment"].isin(exp_sents)]
    if exp_themes:
        subset = subset[subset["ground_truth_theme"].isin(exp_themes)]
    if exp_versions:
        subset = subset[subset["app_version"].isin(exp_versions)]
    if keyword:
        subset = subset[
            subset["review_text"].str.contains(keyword, case=False, na=False)
        ]

    st.caption(f"Showing {len(subset):,} reviews matching explorer filters.")

    if subset.empty:
        st.info("No reviews match the explorer filters.")
        return

    display_cols = [
        "review_date", "rating", "sentiment", "ground_truth_theme",
        "language", "app_version", "helpful_votes", "review_text",
    ]
    display_cols = [c for c in display_cols if c in subset.columns]

    st.dataframe(
        subset[display_cols]
        .sort_values("review_date", ascending=False)
        .rename(columns={
            "review_date": "Date", "rating": "★",
            "sentiment": "Sentiment", "ground_truth_theme": "Issue",
            "language": "Lang", "app_version": "Version",
            "helpful_votes": "👍", "review_text": "Review",
        })
        .head(200),
        width="stretch",
        hide_index=True,
        height=400,
    )


def section_upload_sidebar(reviews: pd.DataFrame) -> None:
    """Render the upload form in the sidebar."""
    st.divider()
    st.markdown("**➕ Add New Reviews**")
    st.caption("Upload a CSV matching the required column format.")

    uploaded_file = st.file_uploader(
        "Choose CSV", type=["csv"], key="upload_file",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        # Preview
        try:
            preview = pd.read_csv(uploaded_file, nrows=5, encoding="utf-8-sig")
            st.markdown("**Preview (first 5 rows):**")
            st.dataframe(preview, width="stretch", hide_index=True)
            uploaded_file.seek(0)
        except Exception:
            st.warning("Could not preview the file.")
            try:
                uploaded_file.seek(0)
            except Exception:
                pass

        col_confirm, col_cancel = st.columns(2)
        with col_confirm:
            if st.button("✅ Confirm Upload", width="stretch", key="btn_confirm"):
                uploaded_file.seek(0)
                conn = get_db_conn()
                report = process_upload(uploaded_file, conn)
                if report["error"]:
                    st.error(f"Upload failed: {report['error']}")
                else:
                    msg = (
                        f"✅ Added **{report['added']}** new review(s). "
                        f"Skipped **{report['duplicates']}** duplicate(s)."
                    )
                    st.session_state["upload_message"] = msg
                    bump_cache()
                    st.rerun()
        with col_cancel:
            if st.button("❌ Cancel", width="stretch", key="btn_cancel"):
                st.rerun()


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="PayEase UPI · Review Intelligence",
        page_icon="📱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    # Init DB on first run
    conn = get_db_conn()

    # Load data (cached by version key)
    cache_key = get_cache_key()
    reviews = _load_reviews_cached(cache_key)
    registry = _load_registry_cached(cache_key)

    if reviews.empty:
        st.error("No review data found. Check the data/payease_upi_reviews_600.csv file.")
        st.stop()

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 📱 PayEase UPI\n### Review Intelligence")
        st.caption("Filter the entire dashboard by date, language, and app version.")
        st.divider()

        st.markdown("**📅 Date range**")
        min_date = reviews["review_date"].min().date()
        max_date = reviews["review_date"].max().date()
        selected_dates = st.date_input(
            "Select dates", value=(min_date, max_date),
            min_value=min_date, max_value=max_date,
            label_visibility="collapsed",
        )
        if isinstance(selected_dates, tuple):
            start_date, end_date = (
                selected_dates if len(selected_dates) == 2
                else (selected_dates[0], selected_dates[0])
            )
        else:
            start_date = end_date = selected_dates

        st.markdown("**🌐 Language**")
        language_options = sorted(reviews["language"].dropna().unique().tolist())
        selected_languages = st.multiselect(
            "Language", options=language_options, default=language_options,
            label_visibility="collapsed",
        )

        st.markdown("**📦 App version**")
        version_options = sorted(reviews["app_version"].dropna().unique().tolist())
        selected_versions = st.multiselect(
            "App version", options=version_options, default=version_options,
            label_visibility="collapsed",
        )

        section_upload_sidebar(reviews)

        st.divider()
        if st.button("🔄 Rebuild Issue Registry", width="stretch",
                     help="Recompute priority scores from all current reviews"):
            rebuild_issue_registry(conn)
            bump_cache()
            st.rerun()

    # ── Upload message ───────────────────────────────────────────────────────
    if st.session_state.get("upload_message"):
        st.success(st.session_state.pop("upload_message"))

    # ── Filter reviews ───────────────────────────────────────────────────────
    filtered = filtered_reviews(
        reviews,
        pd.Timestamp(start_date), pd.Timestamp(end_date),
        selected_languages, selected_versions,
    )

    # ── Compute priority scores from filtered data ───────────────────────────
    if not registry.empty:
        status_map = registry.set_index("theme")["status"].to_dict()
        resolved_at_map = registry.set_index("theme")["resolved_at"].to_dict()
    else:
        status_map, resolved_at_map = {}, {}

    ranking = compute_priority_scores(filtered, status_map, resolved_at_map)

    # ── Page header ──────────────────────────────────────────────────────────
    st.markdown("# 📱 PayEase UPI — App Review Intelligence")
    st.markdown(
        "Full review lifecycle: upload → sentiment analysis → auto-classification "
        "→ priority scoring → issue management → AI insights."
    )

    if filtered.empty:
        st.warning("No reviews match your current filters. Try widening the date range or selecting more options.")
        st.stop()

    # ── Sections ─────────────────────────────────────────────────────────────
    section_kpis(filtered, registry)
    section_overview(filtered, ranking)

    st.markdown("---")
    section_priority_table(ranking, registry)

    st.markdown("---")
    section_issue_management(registry)

    st.markdown("---")
    section_trends(filtered)

    st.markdown("---")
    section_version_analysis(filtered)

    st.markdown("---")
    section_insights(filtered, registry)

    st.markdown("---")
    section_review_explorer(filtered, language_options)

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown("---")
    st.caption(
        "📌 Complaint themes come from `ground_truth_theme` labels. "
        "Sentiment is computed with VADER. Issue classification uses a TF-IDF + LinearSVC model. "
        "Priority scores are recalculated on every filter change. "
        f"Database: `data/payease.db` · Total reviews in DB: {len(reviews):,}"
    )


if __name__ == "__main__":
    main()
