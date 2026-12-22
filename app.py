from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import ui
from karachi_forecast.analytics.eda import compute_eda_summary
from karachi_forecast.config import get_settings
from karachi_forecast.store.hopsworks_store import create_store

st.set_page_config(
    page_title="Karachi Weather & AQI Forecast",
    layout="wide",
    initial_sidebar_state="collapsed",
)

def _deg_to_compass(deg: float) -> str:
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = int((deg + 11.25) / 22.5) % 16
    return dirs[idx]


@st.cache_resource
def _get_store():
    settings = get_settings()
    return settings, create_store(settings)


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _render_agents_tab(store, state: dict) -> None:
    st.subheader("Hazard Advisories by Audience")
    alerts = state.get("alerts_payload", {})
    findings = state.get("hazard_findings", [])

    if findings:
        f_df = pd.DataFrame(findings)[["metric", "severity", "observed_peak", "threshold", "summary"]]
        st.dataframe(f_df, hide_index=True, width="stretch")
    else:
        st.success("All six monitored metrics are within normal baseline thresholds.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**General Public**")
        st.info(alerts.get("general_public", "No active advisory."))
    with c2:
        st.markdown("**Sensitive Groups**")
        st.warning(alerts.get("sensitive_groups", "No active advisory."))
    with c3:
        st.markdown("**Outdoor Workers**")
        st.info(alerts.get("outdoor_workers", "No active advisory."))

    st.divider()
    st.subheader("Agent LLM Call Log")
    calls_df = store.load_agent_call_logs()
    if calls_df.empty:
        st.info("No LLM calls logged yet.")
    else:
        total_calls = len(calls_df)
        failures_df = calls_df[calls_df["status"].isin(["error", "fallback"])]
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Agent Calls", total_calls)
        m2.metric("Successful LLM Calls", int((calls_df["status"] == "success").sum()))
        m3.metric("Fallbacks / Failures", len(failures_df))

        display_cols = [c for c in ["timestamp_utc", "agent_name", "model_id", "status", "latency_ms", "error_message"] if c in calls_df.columns]
        st.dataframe(calls_df.sort_values("timestamp_utc", ascending=False)[display_cols].head(50), hide_index=True, width="stretch")

        if not failures_df.empty:
            with st.expander("Failed / Fallback Agent Calls Log", expanded=False):
                st.dataframe(
                    failures_df.sort_values("timestamp_utc", ascending=False)[display_cols],
                    hide_index=True,
                    width="stretch",
                )

    st.subheader("Recent Forecast Ledger Entries")
    ledger_df = store.load_forecast_ledger()
    if not ledger_df.empty:
        st.dataframe(ledger_df.tail(48), hide_index=True, width="stretch")


def _render_eda_explain_tab(store, settings) -> None:
    eda = store.load_analytics_artifact("eda")
    if not eda:
        feature_df = store.load_features()
        if not feature_df.empty:
            eda = compute_eda_summary(feature_df)

    st.subheader("Exploratory Data Analysis (Karachi Historical Archive)")
    if not eda:
        st.info("Run backfill or EDA script to generate dataset statistics.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Hourly Records", eda.get("total_hours", 0))
        k2.metric("Imputed Rows", eda.get("imputed_rows", 0))
        k3.metric("Imputation Rate", f"{eda.get('imputed_pct', 0.0):.2f}%")
        k4.metric("Coverage End (UTC)", str(eda.get("end_utc", ""))[:16])

        stats = eda.get("summary_stats", {})
        if stats:
            stats_df = pd.DataFrame.from_dict(stats, orient="index").reset_index().rename(columns={"index": "Metric"})
            st.dataframe(stats_df, hide_index=True, width="stretch")

        c_d, c_c = st.columns(2)
        with c_d:
            diurnal = pd.DataFrame(eda.get("diurnal_profile", []))
            if not diurnal.empty:
                metric_choice = st.selectbox(
                    "Diurnal Cycle Metric (PKT Hour 0-23)",
                    [c for c in diurnal.columns if c != "hour_pkt"],
                    index=0,
                )
                fig_d = px.line(diurnal, x="hour_pkt", y=metric_choice, markers=True, title=f"Mean Diurnal Profile: {metric_choice}")
                fig_d.update_layout(template="plotly_white", height=320)
                st.plotly_chart(fig_d, width="stretch")
        with c_c:
            cat_counts = eda.get("aqi_category_counts", {})
            if cat_counts:
                cat_df = pd.DataFrame({"Category": list(cat_counts.keys()), "Hours": list(cat_counts.values())})
                fig_cat = px.bar(cat_df, x="Category", y="Hours", title="Historical US-EPA AQI Category Distribution")
                fig_cat.update_layout(template="plotly_white", height=320)
                st.plotly_chart(fig_cat, width="stretch")

        corr = eda.get("correlation", {})
        if corr.get("columns") and corr.get("matrix"):
            fig_corr = px.imshow(
                corr["matrix"],
                x=corr["columns"],
                y=corr["columns"],
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Feature Correlation Matrix",
            )
            fig_corr.update_layout(height=440)
            st.plotly_chart(fig_corr, width="stretch")

    st.divider()
    st.subheader("Model Explainability (SHAP & LIME)")
    expl_data = store.load_analytics_artifact("explainability")
    if not expl_data:
        st.info("No SHAP/LIME artifacts found yet. Run training (`scripts/run_training.py`) to compute explanations.")
        return

    selected_target = st.selectbox("Select Target Metric for Attribution", list(expl_data.keys()), index=0)
    target_expl = expl_data[selected_target]
    st.caption(
        f"Champion model: **{target_expl.get('model_name')}** ({target_expl.get('model_version')}) · "
        f"Latest local prediction: **{target_expl.get('predicted_value')}**"
    )

    c_shap, c_lime = st.columns(2)
    with c_shap:
        shap_df = pd.DataFrame(target_expl.get("shap_top_features", []))
        if not shap_df.empty:
            fig_shap = px.bar(
                shap_df.sort_values("mean_abs_shap"),
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                title="Global SHAP Feature Importance (mean |SHAP|)",
                color="local_shap",
                color_continuous_scale="RdBu_r",
            )
            fig_shap.update_layout(template="plotly_white", height=380)
            st.plotly_chart(fig_shap, width="stretch")
    with c_lime:
        lime_df = pd.DataFrame(target_expl.get("lime_local_explanation", []))
        if not lime_df.empty:
            fig_lime = px.bar(
                lime_df.sort_values("weight"),
                x="weight",
                y="rule",
                orientation="h",
                title="LIME Local Feature Weights (Latest Forecast)",
                color="weight",
                color_continuous_scale="RdBu_r",
            )
            fig_lime.update_layout(template="plotly_white", height=380)
            st.plotly_chart(fig_lime, width="stretch")


def _render_drift_models_tab(store) -> None:
    st.subheader("Model Registry & Validation Benchmarks")
    bench_df = store.list_model_benchmarks()
    if bench_df.empty:
        st.info("No trained models registered yet.")
    else:
        st.dataframe(
            bench_df.sort_values(["target", "is_champion", "rmse"], ascending=[True, False, True]),
            hide_index=True,
            use_container_width=True,
        )

    st.divider()
    st.subheader("Data Drift & Model Drift Monitoring")
    drift_df = store.load_drift_events()
    if drift_df.empty:
        st.info("No drift checks recorded yet. Run the hourly agent cycle to compute PSI and error drift.")
        return

    drifted_count = int(drift_df["is_drifted"].sum())
    d1, d2, d3 = st.columns(3)
    d1.metric("Total Drift Checks", len(drift_df))
    d2.metric("Drift Alerts Triggered", drifted_count)
    d3.metric("Data Drift Checks", int((drift_df["drift_type"] == "data_drift").sum()))

    latest_dd = drift_df[drift_df["drift_type"] == "data_drift"].drop_duplicates(subset=["metric"], keep="last")
    if not latest_dd.empty:
        fig_dd = px.bar(
            latest_dd,
            x="metric",
            y="score",
            color="is_drifted",
            title="Latest Data Drift PSI by Feature (Threshold = 0.25)",
            color_discrete_map={False: "#1B4965", True: "#C0392B"},
        )
        fig_dd.add_hline(y=0.25, line_dash="dash", line_color="#C0392B")
        fig_dd.update_layout(template="plotly_white", height=310)
        st.plotly_chart(fig_dd, width="stretch")
    st.dataframe(drift_df.sort_values("timestamp_utc", ascending=False).head(50), hide_index=True, width="stretch")


@st.cache_data(ttl=300)
def _load_snapshot():
    _, store = _get_store()
    return store.load_agent_state(), store.load_forecast_ledger(), store.load_features()


@st.fragment(run_every="5m")
def _dashboard() -> None:
    settings, store = _get_store()
    state, ledger, features = _load_snapshot()

    hour = pd.Timestamp.now(tz="Asia/Karachi").floor("h")
    live = ui.live_conditions()
    now, trend, source = {}, pd.DataFrame(), "unavailable"
    if not live.empty:
        now = live[live.index <= hour].iloc[-1].dropna().to_dict()
        trend = live[live.index >= hour].head(24)
        source = "Open-Meteo"
    # A fresh pipeline row takes priority over the public feed
    if not features.empty:
        stamps = pd.to_datetime(features["timestamp_utc"], utc=True)
        recent = features[(stamps <= pd.Timestamp.now(tz="UTC")) & (stamps >= hour - pd.Timedelta(hours=3))]
        if not recent.empty:
            now.update(recent.sort_values("timestamp_utc").iloc[-1].dropna().to_dict())
            source = "Hopsworks pipeline"

    run = pd.DataFrame()
    if not ledger.empty and state.get("run_id"):
        run = ledger[ledger["run_id"] == state["run_id"]]
    if run.empty:
        run = pd.DataFrame(state.get("forecast_rows", []))
    wide = pd.DataFrame()
    if not run.empty:
        run = run.assign(time=pd.to_datetime(run["target_timestamp_utc"], utc=True).dt.tz_convert("Asia/Karachi"))
        wide = run.pivot_table(index="time", columns="metric", values="predicted_value", aggfunc="last")

    if not wide.empty and (wide.index >= hour).any():
        wide = wide[wide.index >= hour]

    tabs = ["Overview", "Report", "Alerts", "Explainability", "Model health"]
    with st.container(key="card_nav"):
        brand, place, bell, user, mode = st.columns([3, 3.4, .9, .4, 1], vertical_alignment="center")
        nav = st.container()
    t = ui.theme(mode.toggle("Dark"))
    ui.backdrop(now)
    brand.markdown(f'<div class="brand">{ui.glyph("logo", size=30)}AirCast Karachi</div>', unsafe_allow_html=True)
    page = nav.segmented_control("Section", tabs, default=tabs[0], label_visibility="collapsed", key="page") or tabs[0]
    user.markdown(ui.glyph("user", size=28), unsafe_allow_html=True)
    updated = "Waiting for first run"
    if state.get("issued_at_utc"):
        minutes = int((pd.Timestamp.now(tz="UTC") - pd.Timestamp(state["issued_at_utc"])).total_seconds() // 60)
        updated = "Updated just now" if minutes < 5 else f"Updated {minutes} min ago"
        if minutes > 90:
            updated = f"⚠️ Data delayed: {updated.lower()}"
    place.markdown(f'<div class="meta">{ui.glyph("pin")}<div>Karachi, Pakistan<br><span class="muted">{updated}</span></div></div>',
                   unsafe_allow_html=True)
    findings = state.get("hazard_findings", [])

    if findings:
        f_df = pd.DataFrame(findings)[["metric", "severity", "observed_peak", "threshold", "summary"]]
        st.dataframe(f_df, hide_index=True, width="stretch")
    else:
        st.success("All six monitored metrics are within normal baseline thresholds.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**General Public**")
        st.info(alerts.get("general_public", "No active advisory."))
    with c2:
        st.markdown("**Sensitive Groups**")
        st.warning(alerts.get("sensitive_groups", "No active advisory."))
    with c3:
        st.markdown("**Outdoor Workers**")
        st.info(alerts.get("outdoor_workers", "No active advisory."))

    st.divider()
    st.subheader("Agent LLM Call Log")
    calls_df = store.load_agent_call_logs()
    if calls_df.empty:
        st.info("No LLM calls logged yet.")
    else:
        total_calls = len(calls_df)
        failures_df = calls_df[calls_df["status"].isin(["error", "fallback"])]
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Agent Calls", total_calls)
        m2.metric("Successful LLM Calls", int((calls_df["status"] == "success").sum()))
        m3.metric("Fallbacks / Failures", len(failures_df))

        display_cols = [c for c in ["timestamp_utc", "agent_name", "model_id", "status", "latency_ms", "error_message"] if c in calls_df.columns]
        st.dataframe(calls_df.sort_values("timestamp_utc", ascending=False)[display_cols].head(50), hide_index=True, width="stretch")

        if not failures_df.empty:
            with st.expander("Failed / Fallback Agent Calls Log", expanded=False):
                st.dataframe(
                    failures_df.sort_values("timestamp_utc", ascending=False)[display_cols],
                    hide_index=True,
                    width="stretch",
                )

    st.subheader("Recent Forecast Ledger Entries")
    ledger_df = store.load_forecast_ledger()
    if not ledger_df.empty:
        st.dataframe(ledger_df.tail(48), hide_index=True, width="stretch")


def _render_eda_explain_tab(store, settings) -> None:
    eda = store.load_analytics_artifact("eda")
    if not eda:
        feature_df = store.load_features()
        if not feature_df.empty:
            eda = compute_eda_summary(feature_df)

    st.subheader("Exploratory Data Analysis (Karachi Historical Archive)")
    if not eda:
        st.info("Run backfill or EDA script to generate dataset statistics.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Hourly Records", eda.get("total_hours", 0))
        k2.metric("Imputed Rows", eda.get("imputed_rows", 0))
        k3.metric("Imputation Rate", f"{eda.get('imputed_pct', 0.0):.2f}%")
        k4.metric("Coverage End (UTC)", str(eda.get("end_utc", ""))[:16])

        stats = eda.get("summary_stats", {})
        if stats:
            stats_df = pd.DataFrame.from_dict(stats, orient="index").reset_index().rename(columns={"index": "Metric"})
            st.dataframe(stats_df, hide_index=True, width="stretch")

        c_d, c_c = st.columns(2)
        with c_d:
            diurnal = pd.DataFrame(eda.get("diurnal_profile", []))
            if not diurnal.empty:
                metric_choice = st.selectbox(
                    "Diurnal Cycle Metric (PKT Hour 0-23)",
                    [c for c in diurnal.columns if c != "hour_pkt"],
                    index=0,
                )
                fig_d = px.line(diurnal, x="hour_pkt", y=metric_choice, markers=True, title=f"Mean Diurnal Profile: {metric_choice}")
                fig_d.update_layout(template="plotly_white", height=320)
                st.plotly_chart(fig_d, width="stretch")
        with c_c:
            cat_counts = eda.get("aqi_category_counts", {})
            if cat_counts:
                cat_df = pd.DataFrame({"Category": list(cat_counts.keys()), "Hours": list(cat_counts.values())})
                fig_cat = px.bar(cat_df, x="Category", y="Hours", title="Historical US-EPA AQI Category Distribution")
                fig_cat.update_layout(template="plotly_white", height=320)
                st.plotly_chart(fig_cat, width="stretch")

        corr = eda.get("correlation", {})
        if corr.get("columns") and corr.get("matrix"):
            fig_corr = px.imshow(
                corr["matrix"],
                x=corr["columns"],
                y=corr["columns"],
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Feature Correlation Matrix",
            )
            fig_corr.update_layout(height=440)
            st.plotly_chart(fig_corr, width="stretch")

    st.divider()
    st.subheader("Model Explainability (SHAP & LIME)")
    expl_data = store.load_analytics_artifact("explainability")
    if not expl_data:
        st.info("No SHAP/LIME artifacts found yet. Run training (`scripts/run_training.py`) to compute explanations.")
        return

    selected_target = st.selectbox("Select Target Metric for Attribution", list(expl_data.keys()), index=0)
    target_expl = expl_data[selected_target]
    st.caption(
        f"Champion model: **{target_expl.get('model_name')}** ({target_expl.get('model_version')}) · "
        f"Latest local prediction: **{target_expl.get('predicted_value')}**"
    )

    c_shap, c_lime = st.columns(2)
    with c_shap:
        shap_df = pd.DataFrame(target_expl.get("shap_top_features", []))
        if not shap_df.empty:
            fig_shap = px.bar(
                shap_df.sort_values("mean_abs_shap"),
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                title="Global SHAP Feature Importance (mean |SHAP|)",
                color="local_shap",
                color_continuous_scale="RdBu_r",
            )
            fig_shap.update_layout(template="plotly_white", height=380)
            st.plotly_chart(fig_shap, width="stretch")
    with c_lime:
        lime_df = pd.DataFrame(target_expl.get("lime_local_explanation", []))
        if not lime_df.empty:
            fig_lime = px.bar(
                lime_df.sort_values("weight"),
                x="weight",
                y="rule",
                orientation="h",
                title="LIME Local Feature Weights (Latest Forecast)",
                color="weight",
                color_continuous_scale="RdBu_r",
            )
            fig_lime.update_layout(template="plotly_white", height=380)
            st.plotly_chart(fig_lime, width="stretch")


def _render_drift_models_tab(store) -> None:
    st.subheader("Model Registry & Validation Benchmarks")
    bench_df = store.list_model_benchmarks()
    if bench_df.empty:
        st.info("No trained models registered yet.")
    else:
        st.dataframe(
            bench_df.sort_values(["target", "is_champion", "rmse"], ascending=[True, False, True]),
            hide_index=True,
            use_container_width=True,
        )

    st.divider()
    st.subheader("Data Drift & Model Drift Monitoring")
    drift_df = store.load_drift_events()
    if drift_df.empty:
        st.info("No drift checks recorded yet. Run the hourly agent cycle to compute PSI and error drift.")
        return

    drifted_count = int(drift_df["is_drifted"].sum())
    d1, d2, d3 = st.columns(3)
    d1.metric("Total Drift Checks", len(drift_df))
    d2.metric("Drift Alerts Triggered", drifted_count)
    d3.metric("Data Drift Checks", int((drift_df["drift_type"] == "data_drift").sum()))

    latest_dd = drift_df[drift_df["drift_type"] == "data_drift"].drop_duplicates(subset=["metric"], keep="last")
    if not latest_dd.empty:
        fig_dd = px.bar(
            latest_dd,
            x="metric",
            y="score",
            color="is_drifted",
            title="Latest Data Drift PSI by Feature (Threshold = 0.25)",
            color_discrete_map={False: "#1B4965", True: "#C0392B"},
        )
        fig_dd.add_hline(y=0.25, line_dash="dash", line_color="#C0392B")
        fig_dd.update_layout(template="plotly_white", height=310)
        st.plotly_chart(fig_dd, width="stretch")
    st.dataframe(drift_df.sort_values("timestamp_utc", ascending=False).head(50), hide_index=True, width="stretch")


@st.cache_data(ttl=300)
def _load_snapshot():
    _, store = _get_store()
    return store.load_agent_state(), store.load_forecast_ledger(), store.load_features()


@st.fragment(run_every="5m")
def _dashboard() -> None:
    settings, store = _get_store()
    state, ledger, features = _load_snapshot()

    hour = pd.Timestamp.now(tz="Asia/Karachi").floor("h")
    live = ui.live_conditions()
    now, trend, source = {}, pd.DataFrame(), "unavailable"
    if not live.empty:
        now = live[live.index <= hour].iloc[-1].dropna().to_dict()
        trend = live[live.index >= hour].head(24)
        source = "Open-Meteo"
    # A fresh pipeline row takes priority over the public feed
    if not features.empty:
        stamps = pd.to_datetime(features["timestamp_utc"], utc=True)
        recent = features[(stamps <= pd.Timestamp.now(tz="UTC")) & (stamps >= hour - pd.Timedelta(hours=3))]
        if not recent.empty:
            now.update(recent.sort_values("timestamp_utc").iloc[-1].dropna().to_dict())
            source = "Hopsworks pipeline"

    run = pd.DataFrame()
    if not ledger.empty and state.get("run_id"):
        run = ledger[ledger["run_id"] == state["run_id"]]
    if run.empty:
        run = pd.DataFrame(state.get("forecast_rows", []))
    wide = pd.DataFrame()
    if not run.empty:
        run = run.assign(time=pd.to_datetime(run["target_timestamp_utc"], utc=True).dt.tz_convert("Asia/Karachi"))
        wide = run.pivot_table(index="time", columns="metric", values="predicted_value", aggfunc="last")

    if not wide.empty and (wide.index >= hour).any():
        wide = wide[wide.index >= hour]

    tabs = ["Overview", "Report", "Alerts", "Explainability", "Model health"]
    with st.container(key="card_nav"):
        brand, place, bell, user, mode = st.columns([3, 3.4, .9, .4, 1], vertical_alignment="center")
        nav = st.container()
    t = ui.theme(mode.toggle("Dark"))
    ui.backdrop(now)
    brand.markdown(f'<div class="brand">{ui.glyph("logo", size=30)}AirCast Karachi</div>', unsafe_allow_html=True)
    page = nav.segmented_control("Section", tabs, default=tabs[0], label_visibility="collapsed", key="page") or tabs[0]
    user.markdown(ui.glyph("user", size=28), unsafe_allow_html=True)
    updated = "Waiting for first run"
    if state.get("issued_at_utc"):
        minutes = int((pd.Timestamp.now(tz="UTC") - pd.Timestamp(state["issued_at_utc"])).total_seconds() // 60)
        updated = "Updated just now" if minutes < 5 else f"Updated {minutes} min ago"
        if minutes > 90:
            updated = f"⚠️ Data delayed: {updated.lower()}"
    place.markdown(f"📍 Karachi, Pakistan  \n{updated}")
    findings = state.get("hazard_findings", [])
    alerts = state.get("alerts_payload", {})
    with bell.popover(f"🔔 {len(findings)}"):
        for item in findings:
            st.write(item.get("summary", ""))
        if not findings:
            st.write("No active hazards.")
    if findings and alerts.get("general_public"):
        ui.card(f'<div class="alert">{ui.glyph("alert", "#e06c12", 26)}<div>{html.escape(alerts["general_public"])}</div></div>')

    if page == tabs[0]:
        ui.hero()
        ui.overview(now, trend, wide, t)
        st.caption(f"Current conditions: {source}. Forecasts: your models.")
    elif page == tabs[1]:
        ui.report(state)
    elif page == tabs[2]:
        _render_agents_tab(store, state)
    elif page == tabs[3]:
        _render_eda_explain_tab(store, settings)
    else:
        _render_drift_models_tab(store)


_dashboard()
