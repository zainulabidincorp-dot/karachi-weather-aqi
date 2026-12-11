from __future__ import annotations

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

from karachi_forecast.analytics.eda import compute_eda_summary
from karachi_forecast.config import get_settings
from karachi_forecast.domain.epa_aqi import EPA_CATEGORIES, aqi_category
from karachi_forecast.store.hopsworks_store import create_store

st.set_page_config(
    page_title="Karachi Weather & AQI Forecast",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1320px; }
    .section-card {
        background: #FFFFFF;
        border: 1px solid #E4E7EC;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .report-box {
        background: #FFFFFF;
        border-left: 4px solid #1B4965;
        border-top: 1px solid #E4E7EC;
        border-right: 1px solid #E4E7EC;
        border-bottom: 1px solid #E4E7EC;
        border-radius: 6px;
        padding: 1.15rem 1.35rem;
        line-height: 1.6;
    }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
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


def _render_forecast_tab(forecast_df: pd.DataFrame, state: dict) -> None:
    if forecast_df.empty:
        st.info("No forecasts recorded yet. Run the feature, training, and agent scripts to populate the Forecast Ledger.")
        return

    fc = forecast_df.copy()
    fc["target_ts_pkt"] = pd.to_datetime(fc["target_timestamp_utc"], utc=True).dt.tz_convert("Asia/Karachi")
    fc = fc.sort_values("target_ts_pkt")

    col_left, col_right = st.columns([2.2, 1.0], gap="large")

    with col_left:
        st.subheader("24-Hour Metric Trajectories (Asia/Karachi)")

        # 1) US-EPA AQI Chart with category bands
        aqi_df = fc[fc["metric"] == "aqi"]
        if not aqi_df.empty:
            fig_aqi = go.Figure()
            for low, high, label, color in EPA_CATEGORIES:
                fig_aqi.add_hrect(y0=low, y1=high, fillcolor=color, opacity=0.08, line_width=0)
            fig_aqi.add_trace(
                go.Scatter(
                    x=aqi_df["target_ts_pkt"],
                    y=aqi_df["predicted_value"],
                    mode="lines+markers",
                    name="Forecast AQI",
                    line=dict(color="#1B4965", width=2.5),
                    marker=dict(size=6),
                )
            )
            ymax = max(180.0, float(aqi_df["predicted_value"].max()) * 1.15)
            fig_aqi.update_layout(
                title="US-EPA Air Quality Index (0-500 Scale)",
                yaxis_title="AQI (US EPA)",
                yaxis=dict(range=[0, min(500.0, ymax)]),
                height=300,
                margin=dict(l=40, r=20, t=40, b=30),
                template="plotly_white",
            )
            st.plotly_chart(fig_aqi, width="stretch")

        # 2) Temperature & Humidity
        temp_df = fc[fc["metric"] == "temperature_c"]
        hum_df = fc[fc["metric"] == "humidity_pct"]
        fig_th = make_subplots(specs=[[{"secondary_y": True}]])
        if not temp_df.empty:
            fig_th.add_trace(
                go.Scatter(
                    x=temp_df["target_ts_pkt"],
                    y=temp_df["predicted_value"],
                    name="Temperature (C)",
                    line=dict(color="#C0392B", width=2.2),
                ),
                secondary_y=False,
            )
        if not hum_df.empty:
            fig_th.add_trace(
                go.Scatter(
                    x=hum_df["target_ts_pkt"],
                    y=hum_df["predicted_value"],
                    name="Humidity (%)",
                    line=dict(color="#2980B9", width=2.0, dash="dot"),
                ),
                secondary_y=True,
            )
        fig_th.update_layout(
            title="Temperature (C) & Relative Humidity (%)",
            height=290,
            margin=dict(l=40, r=40, t=40, b=30),
            template="plotly_white",
            legend=dict(orientation="h", y=1.12),
        )
        fig_th.update_yaxes(title_text="Temp (C)", secondary_y=False)
        fig_th.update_yaxes(title_text="Humidity (%)", range=[0, 100], secondary_y=True)
        st.plotly_chart(fig_th, width="stretch")

        # 3) Precipitation & UV Index
        precip_df = fc[fc["metric"] == "precipitation_mm"]
        prob_df = fc[fc["metric"] == "rain_probability_pct"]
        uv_df = fc[fc["metric"] == "uv_index"]
        c_p, c_u = st.columns(2)
        with c_p:
            fig_p = make_subplots(specs=[[{"secondary_y": True}]])
            if not precip_df.empty:
                fig_p.add_trace(
                    go.Bar(x=precip_df["target_ts_pkt"], y=precip_df["predicted_value"], name="Precip (mm)", marker_color="#3498DB"),
                    secondary_y=False,
                )
            if not prob_df.empty:
                fig_p.add_trace(
                    go.Scatter(x=prob_df["target_ts_pkt"], y=prob_df["predicted_value"], name="Rain Prob (%)", line=dict(color="#1B4965", width=2)),
                    secondary_y=True,
                )
            fig_p.update_layout(
                title="Precipitation (mm) & Rain Probability (%)",
                height=260,
                margin=dict(l=35, r=35, t=40, b=30),
                template="plotly_white",
                legend=dict(orientation="h", y=1.15),
            )
            fig_p.update_yaxes(title_text="mm/h", secondary_y=False)
            fig_p.update_yaxes(title_text="%", range=[0, 100], secondary_y=True)
            st.plotly_chart(fig_p, width="stretch")
        with c_u:
            fig_uv = go.Figure()
            if not uv_df.empty:
                fig_uv.add_trace(
                    go.Scatter(
                        x=uv_df["target_ts_pkt"],
                        y=uv_df["predicted_value"],
                        fill="tozeroy",
                        name="UV Index",
                        line=dict(color="#D97706", width=2),
                    )
                )
            fig_uv.update_layout(
                title="Solar UV Index",
                yaxis_title="UV Index",
                yaxis=dict(range=[0, 14]),
                height=260,
                margin=dict(l=35, r=20, t=40, b=30),
                template="plotly_white",
            )
            st.plotly_chart(fig_uv, width="stretch")

        # 4) Wind speed & direction
        ws_df = fc[fc["metric"] == "wind_speed_kmh"]
        wd_df = fc[fc["metric"] == "wind_direction_deg"]
        fig_w = make_subplots(specs=[[{"secondary_y": True}]])
        if not ws_df.empty:
            fig_w.add_trace(
                go.Scatter(x=ws_df["target_ts_pkt"], y=ws_df["predicted_value"], name="Wind Speed (km/h)", line=dict(color="#0F766E", width=2.2)),
                secondary_y=False,
            )
        if not wd_df.empty:
            fig_w.add_trace(
                go.Scatter(
                    x=wd_df["target_ts_pkt"],
                    y=wd_df["predicted_value"],
                    mode="markers",
                    name="Direction (deg)",
                    marker=dict(color="#64748B", size=7),
                ),
                secondary_y=True,
            )
        fig_w.update_layout(
            title="Wind Speed (km/h) & Bearing (deg)",
            height=260,
            margin=dict(l=40, r=40, t=40, b=30),
            template="plotly_white",
            legend=dict(orientation="h", y=1.12),
        )
        fig_w.update_yaxes(title_text="km/h", secondary_y=False)
        fig_w.update_yaxes(title_text="Degrees", range=[0, 360], secondary_y=True)
        st.plotly_chart(fig_w, width="stretch")

    with col_right:
        st.subheader("Daily Weather Report")
        report_text = state.get("weather_report", "").strip()
        if report_text:
            paragraphs = [p.strip() for p in report_text.split("\n\n") if p.strip()]
            headline = paragraphs[0] if paragraphs else "Karachi Weather Briefing"
            body = "<br><br>".join(paragraphs[1:]) if len(paragraphs) > 1 else ""
            st.markdown(
                f"<div class='report-box'><strong>{headline}</strong><br><br>{body}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Weather report has not been generated yet.")

        st.subheader("24h Summary Table")
        summary = state.get("forecast_summary", {})
        if summary:
            sum_df = pd.DataFrame.from_dict(summary, orient="index").reset_index().rename(columns={"index": "Metric"})
            st.dataframe(sum_df, hide_index=True, width="stretch")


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
    eda_path = settings.artifacts_dir / "eda" / "eda_summary.json"
    eda = _load_json(eda_path)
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
    expl_path = settings.artifacts_dir / "explainability" / "explanations.json"
    expl_data = _load_json(expl_path)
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


def main() -> None:
    settings, store = _get_store()
    state = store.load_agent_state()
    ledger_df = store.load_forecast_ledger()

    latest_run_id = state.get("run_id")
    if not ledger_df.empty and latest_run_id:
        latest_fc = ledger_df[ledger_df["run_id"] == latest_run_id].copy()
    elif not ledger_df.empty:
        last_ts = ledger_df["issued_at_utc"].max()
        latest_fc = ledger_df[ledger_df["issued_at_utc"] == last_ts].copy()
    else:
        latest_fc = pd.DataFrame()

    st.title("Karachi 24-Hour Weather & Air Quality Forecast")
    backend_label = "Hopsworks Feature Store" if settings.use_hopsworks else "Local Parquet Store"
    issued_pkt = state.get("issued_at_pkt", "Pending first agent run")
    st.caption(f"Karachi, Pakistan (24.8607 N, 67.0011 E) · US-EPA AQI (0-500) · Updated: {issued_pkt} · Store: {backend_label}")

    summary = state.get("forecast_summary", {})
    if summary:
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        aqi_max = summary.get("aqi", {}).get("max", 0.0)
        aqi_label, _ = aqi_category(aqi_max)
        k1.metric("Peak AQI (US EPA)", f"{aqi_max:.0f}", aqi_label)
        t_min = summary.get("temperature_c", {}).get("min", 0.0)
        t_max = summary.get("temperature_c", {}).get("max", 0.0)
        k2.metric("Temp Range", f"{t_min:.1f} - {t_max:.1f} C")
        rain_max = summary.get("precipitation_mm", {}).get("max", 0.0)
        prob_max = summary.get("rain_probability_pct", {}).get("max", 0.0)
        k3.metric("Precip / Prob", f"{rain_max:.1f} mm", f"{prob_max:.0f}% peak")
        hum_mean = summary.get("humidity_pct", {}).get("mean", 0.0)
        k4.metric("Humidity (Mean)", f"{hum_mean:.0f}%")
        uv_max = summary.get("uv_index", {}).get("max", 0.0)
        k5.metric("Peak UV Index", f"{uv_max:.1f}")
        ws_mean = summary.get("wind_speed_kmh", {}).get("mean", 0.0)
        wd_mean = summary.get("wind_direction_deg", {}).get("mean", 0.0)
        k6.metric("Wind", f"{ws_mean:.1f} km/h", f"{_deg_to_compass(wd_mean)} ({wd_mean:.0f} deg)")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "24h Forecast & Report",
            "Agent Activity & Alerts",
            "EDA & Explainability (SHAP/LIME)",
            "Drift & Model Registry",
        ]
    )

    with tab1:
        _render_forecast_tab(latest_fc, state)
    with tab2:
        _render_agents_tab(store, state)
    with tab3:
        _render_eda_explain_tab(store, settings)
    with tab4:
        _render_drift_models_tab(store)


if __name__ == "__main__":
    main()
