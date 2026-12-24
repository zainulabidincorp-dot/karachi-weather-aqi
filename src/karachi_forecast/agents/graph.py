from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, StateGraph

from karachi_forecast.agents.drift import (
    evaluate_data_drift,
    evaluate_model_drift,
    trigger_github_retrain_dispatch,
)
from karachi_forecast.agents.llm_client import GroqAgentClient
from karachi_forecast.agents.templates import fallback_alerts_json, fallback_weather_report
from karachi_forecast.config import Settings, get_settings
from karachi_forecast.data.features import get_model_feature_columns, split_training_and_inference
from karachi_forecast.domain.hazards import evaluate_metric_hazards
from karachi_forecast.domain.schemas import PRIMARY_TARGETS, TARGET_BOUNDS, ForecastRecord
from karachi_forecast.modeling.fallback import FALLBACK_NAME, safe_predict
from karachi_forecast.store.base import FeatureStoreBackend

logger = logging.getLogger(__name__)


class ForecastAgentState(TypedDict, total=False):
    run_id: str
    issued_at_utc: str
    issued_at_pkt: str
    forecast_rows: list[dict[str, Any]]
    forecast_summary: dict[str, dict[str, float]]
    hazard_findings: list[dict[str, Any]]
    alerts_payload: dict[str, str]
    new_alert_triggered: bool
    previous_alert_signature: str
    weather_report: str
    last_report_date_pkt: str
    drift_events: list[dict[str, Any]]
    retrain_requested: bool
    retrain_dispatch_result: dict[str, Any]
    agent_calls: list[dict[str, Any]]


def _summarize_forecasts(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    summary: dict[str, dict[str, float]] = {}
    for metric, grp in df.groupby("metric"):
        vals = pd.to_numeric(grp["predicted_value"], errors="coerce").dropna()
        if vals.empty:
            continue
        summary[str(metric)] = {
            "min": round(float(vals.min()), 2),
            "max": round(float(vals.max()), 2),
            "mean": round(float(vals.mean()), 2),
        }
    return summary


def build_agent_graph(store: FeatureStoreBackend, settings: Settings | None = None):
    """Build the 4-node LangGraph StateGraph sharing state through the Forecast Ledger & store."""
    cfg = settings or get_settings()
    llm = GroqAgentClient(api_key=cfg.groq_api_key, model=cfg.groq_model)

    def forecast_node(state: ForecastAgentState) -> ForecastAgentState:
        feature_df = store.load_features()
        if feature_df.empty:
            raise RuntimeError("Cannot run Forecast Agent: feature store has no data.")

        raw_obs = store.load_raw_observations()
        if not raw_obs.empty:
            backfilled = store.backfill_ledger_actuals(raw_obs)
            if backfilled:
                logger.info("Backfilled %d realized ledger observations.", backfilled)

        _, inference_df = split_training_and_inference(feature_df)
        inference_df = inference_df.sort_values("timestamp_utc").tail(24).reset_index(drop=True)
        if inference_df.empty:
            raise RuntimeError("No valid inference rows found in feature store.")

        run_id = state.get("run_id") or f"run-{uuid.uuid4().hex[:10]}"
        now_utc = datetime.now(timezone.utc)
        now_pkt = now_utc + timedelta(hours=5)

        feature_cols = get_model_feature_columns(inference_df)
        records: list[dict[str, Any]] = []

        target_timestamps = pd.to_datetime(inference_df["timestamp_utc"], utc=True) + pd.Timedelta(hours=24)

        scalar_targets = [t for t in PRIMARY_TARGETS if t != "wind_direction_deg"]
        ledger = store.load_forecast_ledger()
        for metric in scalar_targets:
            preds, model_name, model_version = safe_predict(store, metric, inference_df, feature_cols, ledger)
            lo, hi = TARGET_BOUNDS.get(metric, (-1e9, 1e9))
            preds = np.clip(preds, lo, hi)
            for idx, pred_val in enumerate(preds):
                records.append(
                    ForecastRecord(
                        run_id=run_id,
                        issued_at_utc=now_utc.isoformat(),
                        target_timestamp_utc=target_timestamps.iloc[idx].isoformat(),
                        horizon_h=idx + 1,
                        metric=metric,
                        model_name=model_name,
                        model_version=model_version,
                        predicted_value=round(float(pred_val), 3),
                    ).to_dict()
                )

        # Circular wind direction reconstruction from sin & cos champions
        sin_preds, sin_name, sin_version = safe_predict(store, "wind_dir_sin", inference_df, feature_cols, ledger)
        cos_preds, cos_name, cos_version = safe_predict(store, "wind_dir_cos", inference_df, feature_cols, ledger)
        # The two components only make sense as a pair
        if FALLBACK_NAME in (sin_name, cos_name):
            sin_preds = inference_df["wind_dir_sin"].to_numpy(dtype=float)
            cos_preds = inference_df["wind_dir_cos"].to_numpy(dtype=float)
            sin_name, sin_version = FALLBACK_NAME, "fallback"
        deg_preds = (np.rad2deg(np.arctan2(sin_preds, cos_preds)) + 360.0) % 360.0
        for idx, deg_val in enumerate(deg_preds):
            records.append(
                ForecastRecord(
                    run_id=run_id,
                    issued_at_utc=now_utc.isoformat(),
                    target_timestamp_utc=target_timestamps.iloc[idx].isoformat(),
                    horizon_h=idx + 1,
                    metric="wind_direction_deg",
                    model_name=sin_name,
                    model_version=sin_version,
                    predicted_value=round(float(deg_val), 2),
                ).to_dict()
            )

        store.append_forecast_ledger(records)
        summary = _summarize_forecasts(records)
        return {
            **state,
            "run_id": run_id,
            "issued_at_utc": now_utc.isoformat(),
            "issued_at_pkt": now_pkt.strftime("%Y-%m-%d %H:%M PKT"),
            "forecast_rows": records,
            "forecast_summary": summary,
        }

    def alert_node(state: ForecastAgentState) -> ForecastAgentState:
        summary = state.get("forecast_summary", {})
        findings = evaluate_metric_hazards(summary)
        signature = "|".join(f"{f.metric}:{f.severity}" for f in findings) if findings else "normal"
        prev_signature = state.get("previous_alert_signature", "")
        new_alert_triggered = bool(findings and signature != prev_signature)

        sys_prompt = (
            "You are a meteorological & public health hazard officer for Karachi, Pakistan. "
            "Respond ONLY with valid JSON containing keys: overall_level, general_public, sensitive_groups, outdoor_workers. "
            "Use US-EPA AQI (0-500) and exact forecast numbers. Keep each field concise (1-2 sentences)."
        )
        findings_text = "\n".join(f"- {f.metric} [{f.severity}]: {f.summary}" for f in findings) or "None (normal bounds)."
        user_prompt = (
            f"Karachi 24h forecast summary:\n{json.dumps(summary, indent=2)}\n\n"
            f"Fixed rule hazard triggers:\n{findings_text}"
        )

        raw_response, call_rec = llm.invoke_with_fallback(
            agent_name="alert_agent",
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            fallback_fn=lambda: fallback_alerts_json(findings, summary),
        )

        try:
            # Strip optional markdown fence if LLM wrapped JSON
            cleaned = raw_response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`")
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:].strip()
            alerts_payload = json.loads(cleaned)
            for req_key in ("overall_level", "general_public", "sensitive_groups", "outdoor_workers"):
                if req_key not in alerts_payload:
                    raise ValueError(f"Missing key '{req_key}' in alert JSON.")
        except Exception as exc:
            logger.warning("Alert JSON parse failed (%s); falling back to deterministic template.", exc)
            call_rec.status = "fallback"
            call_rec.error_message = f"JSON parse error: {exc}"
            alerts_payload = json.loads(fallback_alerts_json(findings, summary))

        calls = list(state.get("agent_calls", []))
        calls.append(call_rec.to_dict())
        store.append_agent_call_logs([call_rec.to_dict()])

        return {
            **state,
            "hazard_findings": [f.__dict__ for f in findings],
            "alerts_payload": alerts_payload,
            "new_alert_triggered": new_alert_triggered,
            "previous_alert_signature": signature,
            "agent_calls": calls,
        }

    def weather_report_node(state: ForecastAgentState) -> ForecastAgentState:
        now_pkt_date = state.get("issued_at_pkt", "")[:10]
        last_report_date = state.get("last_report_date_pkt", "")
        should_write = (
            not state.get("weather_report")
            or (now_pkt_date and now_pkt_date != last_report_date)
            or bool(state.get("new_alert_triggered"))
        )
        if not should_write:
            return state

        summary = state.get("forecast_summary", {})
        alerts_payload = state.get("alerts_payload", {})
        findings_objs = []
        from karachi_forecast.domain.hazards import AlertFinding

        for item in state.get("hazard_findings", []):
            findings_objs.append(AlertFinding(**item))

        sys_prompt = (
            "You are a broadcast meteorologist writing the daily Karachi Weather & Air Quality Briefing. "
            "Write a crisp, factual 3-paragraph news-style report (headline + 2 short paragraphs) using only the provided numbers. "
            "No emojis, no filler."
        )
        user_prompt = (
            f"Issued at: {state.get('issued_at_pkt')}\n"
            f"24h Forecast Summary:\n{json.dumps(summary, indent=2)}\n\n"
            f"Hazard Advisories:\n{json.dumps(alerts_payload, indent=2)}"
        )

        report_text, call_rec = llm.invoke_with_fallback(
            agent_name="weather_report_agent",
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            fallback_fn=lambda: fallback_weather_report(summary, findings_objs, state.get("issued_at_pkt", "")),
        )

        calls = list(state.get("agent_calls", []))
        calls.append(call_rec.to_dict())
        store.append_agent_call_logs([call_rec.to_dict()])

        return {
            **state,
            "weather_report": report_text,
            "last_report_date_pkt": now_pkt_date,
            "agent_calls": calls,
        }

    def drift_node(state: ForecastAgentState) -> ForecastAgentState:
        feature_df = store.load_features()
        train_df, _ = split_training_and_inference(feature_df)
        live_window = feature_df.sort_values("timestamp_utc").tail(48)
        ref_window = train_df.iloc[:-48] if len(train_df) > 96 else train_df

        data_events = evaluate_data_drift(ref_window, live_window)
        ledger_df = store.load_forecast_ledger()
        model_events = evaluate_model_drift(ledger_df, store)

        all_events = [e.to_dict() for e in (data_events + model_events)]
        if all_events:
            store.append_drift_events(all_events)

        drifted = [e for e in all_events if e["is_drifted"]]
        retrain_requested = len(drifted) > 0
        dispatch_result: dict[str, Any] = {"dispatched": False, "reason": "no_drift"}
        if retrain_requested:
            logger.warning("Drift detected on %d metrics; requesting training run.", len(drifted))
            dispatch_result = trigger_github_retrain_dispatch(cfg)

        return {
            **state,
            "drift_events": all_events,
            "retrain_requested": retrain_requested,
            "retrain_dispatch_result": dispatch_result,
        }

    graph = StateGraph(ForecastAgentState)
    graph.add_node("forecast_agent", forecast_node)
    graph.add_node("alert_agent", alert_node)
    graph.add_node("weather_report_agent", weather_report_node)
    graph.add_node("drift_agent", drift_node)

    graph.set_entry_point("forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "weather_report_agent")
    graph.add_edge("weather_report_agent", "drift_agent")
    graph.add_edge("drift_agent", END)

    return graph.compile()


def run_agent_cycle(store: FeatureStoreBackend, settings: Settings | None = None) -> ForecastAgentState:
    """Load persisted shared state, run the 4-agent LangGraph pipeline, and save updated state."""
    prior_state = store.load_agent_state()
    initial_state: ForecastAgentState = {
        "previous_alert_signature": prior_state.get("previous_alert_signature", ""),
        "last_report_date_pkt": prior_state.get("last_report_date_pkt", ""),
        "weather_report": prior_state.get("weather_report", ""),
        "agent_calls": [],
    }
    compiled = build_agent_graph(store=store, settings=settings)
    final_state = compiled.invoke(initial_state)

    store.save_agent_state(final_state)
    return final_state
