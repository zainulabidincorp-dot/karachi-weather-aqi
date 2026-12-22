"""Presentation layer: theme, weather backdrop, and overview cards."""
from html import escape
import random

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

THEMES = {
    False: dict(top="#c7dbf1", bottom="#f4f8fd", card="rgba(255,255,255,.76)", text="#14233f", muted="#4a5b75", grid="#d5dfec", accent="#1f63d1"),
    True: dict(top="#111b2b", bottom="#24364f", card="rgba(30,45,66,.82)", text="#e8eef7", muted="#a9b8ce", grid="#394c68", accent="#7faaf0"),
}
BANDS = [(50, "Good", "#2e9e5b"), (100, "Moderate", "#c99a00"), (150, "Unhealthy for sensitive groups", "#e06c12"),
         (200, "Unhealthy", "#d93650"), (300, "Very unhealthy", "#8e4ba8"), (500, "Hazardous", "#7e1f35")]


def band(aqi):
    return next(((label, color) for top, label, color in BANDS if aqi <= top + 0.5), BANDS[-1][1:])


def has(row, key):
    return key in row and pd.notna(row[key])


def fmt(row, key, unit="", digits=0):
    return f"{float(row[key]):.{digits}f}{unit}" if has(row, key) else "n/a"


def theme(dark):
    t = THEMES[dark]
    st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
[data-testid="stAppViewContainer"]{{background:linear-gradient(180deg,{t['top']},{t['bottom']});}}
[data-testid="stHeader"]{{background:transparent;}}
[data-testid="stMainBlockContainer"]{{max-width:1360px;padding-top:2.5rem;position:relative;z-index:1;}}
[data-testid="stMainBlockContainer"] :is(h1,h2,h3,p,label,div.card){{font-family:'Plus Jakarta Sans',sans-serif;color:{t['text']};}}
[data-testid="stMainBlockContainer"] button p{{color:inherit;}}
[data-testid="stMainBlockContainer"] button{{background:{t['card']};color:{t['text']};}}
.card,[class*="st-key-card_"]{{background:{t['card']};backdrop-filter:blur(14px);border:1px solid rgba(255,255,255,.3);border-radius:18px;box-shadow:0 8px 26px rgba(20,45,90,.13);padding:16px 20px;margin-bottom:8px;}}
.big{{font-size:3.4rem;font-weight:800;line-height:1.1;}}
.muted{{color:{t['muted']};font-size:.85rem;}}
.row{{display:flex;flex-wrap:wrap;gap:14px;justify-content:space-between;align-items:center;}}
.badge{{display:inline-block;border-radius:8px;padding:2px 9px;color:#fff;font-weight:600;font-size:.8rem;}}
.strip{{display:flex;gap:8px;overflow-x:auto;}}
.strip div{{min-width:76px;text-align:center;border-radius:12px;padding:8px 4px;}}
.sky{{position:fixed;inset:0;pointer-events:none;overflow:hidden;z-index:0;}}
.sky i{{position:absolute;top:-10vh;animation:fall linear infinite;}}
.rain i{{width:1.5px;height:22px;background:#4f86c6;opacity:.5;}}
.snow i{{width:7px;height:7px;border-radius:50%;background:#fff;box-shadow:0 0 4px #9ab;}}
.haze{{position:fixed;inset:-20%;pointer-events:none;background:radial-gradient(ellipse at 30% 60%,rgba(176,145,105,.45),transparent 60%),radial-gradient(ellipse at 75% 30%,rgba(150,140,125,.4),transparent 55%);animation:drift 26s ease-in-out infinite alternate;}}
@keyframes fall{{to{{transform:translate(-4vw,115vh);}}}}
@keyframes drift{{to{{transform:translateX(9%);}}}}
@media (prefers-reduced-motion:reduce){{.sky,.haze{{animation:none}}.sky i{{display:none}}}}
</style>""", unsafe_allow_html=True)
    return t


def backdrop(now):
    layers = ""
    rain = has(now, "precipitation_mm") and now["precipitation_mm"] > 0.1
    cold = has(now, "temperature_c") and now["temperature_c"] <= 10
    if has(now, "aqi") and now["aqi"] > 100:
        layers += f'<div class="haze" style="opacity:{1 if now["aqi"] > 150 else .55}"></div>'
    if rain or cold:
        rng = random.Random(7)
        drops = "".join(
            f'<i style="left:{rng.uniform(0, 104):.1f}%;animation-duration:{rng.uniform(.7, 1.3) if rain else rng.uniform(7, 13):.1f}s;animation-delay:-{rng.uniform(0, 9):.1f}s"></i>'
            for _ in range(50))
        layers += f'<div class="sky {"rain" if rain else "snow"}">{drops}</div>'
    st.markdown(layers, unsafe_allow_html=True)


def card(body):
    st.markdown(f'<div class="card">{body}</div>', unsafe_allow_html=True)


def chart(key, x, series, t, height=250):
    fig = go.Figure([go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(width=3, shape="spline", color=color),
                                fill="tozeroy" if len(series) == 1 else None) for name, y, color in series])
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=t["text"]), hovermode="x unified",
                      showlegend=len(series) > 1, legend=dict(orientation="h", y=1.15))
    fig.update_yaxes(gridcolor=t["grid"])
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(fig, width="stretch", key=key, theme=None)


def overview(now, history, wide, t):
    left, right = st.columns([1, 2])
    with left:
        if has(now, "aqi"):
            label, color = band(now["aqi"])
            angle = min(now["aqi"], 300) / 300 * 180
            card(f'<div class="row"><div style="width:130px;height:65px;border-radius:130px 130px 0 0;background:conic-gradient(from 270deg at 50% 100%,{color} {angle}deg,{t["grid"]} 0 180deg,transparent 0)"></div>'
                 f'<div><div class="muted">Current AQI</div><div class="big">{now["aqi"]:.0f}</div></div></div><span class="badge" style="background:{color}">{label}</span>')
        else:
            card("Current AQI is unavailable.")
    with right:
        cloud = now.get("cloud_cover_pct", 0)
        sky = "Rain" if now.get("precipitation_mm", 0) > 0.1 else "Cloudy" if cloud > 60 else "Partly cloudy" if cloud > 25 else "Clear"
        stats = [("Humidity", fmt(now, "humidity_pct", "%")), ("Wind", fmt(now, "wind_speed_kmh", " km/h")),
                 ("Feels like", fmt(now, "heat_index_c", "°C")), ("UV index", fmt(now, "uv_index", "", 1))]
        card(f'<b>Weather now</b><div class="row"><div><div class="big">{fmt(now, "temperature_c", "°C")}</div>{sky}</div>'
             + "".join(f'<div><div class="muted">{a}</div><h3>{b}</h3></div>' for a, b in stats) + "</div>")

    if wide.empty:
        st.info("No forecast yet. It appears after the next hourly pipeline run.")
    else:
        if "aqi" in wide:
            with st.container(key="card_aqi"):
                st.markdown("**AQI forecast, next 24 hours**")
                chart("aqi", wide.index, [("AQI", wide["aqi"], t["accent"])], t)
            tiles = "".join(
                f'<div style="background:{band(v)[1]}22;border-bottom:4px solid {band(v)[1]}" title="{band(v)[0]}">'
                f'<span class="muted">{ts:%I %p}</span><h3>{v:.0f}</h3></div>' for ts, v in wide["aqi"].dropna().items())
            card(f'<div class="strip">{tiles}</div>')
        metrics = [("temperature_c", "Temperature (°C)"), ("humidity_pct", "Humidity (%)"),
                   ("rain_probability_pct", "Rain chance (%)"), ("precipitation_mm", "Precipitation (mm)"),
                   ("uv_index", "UV index"), ("wind_speed_kmh", "Wind (km/h)")]
        for i, col in enumerate(st.columns(3) + st.columns(3)):
            key, title = metrics[i]
            if key in wide:
                with col, st.container(key=f"card_{key}"):
                    st.markdown(f"**{title}**")
                    chart(key, wide.index, [(title, wide[key], t["accent"])], t, 160)

    pollutants = [("pm2_5", "PM2.5", "#d93650"), ("pm10", "PM10", "#e06c12"), ("no2", "NO₂", t["accent"]), ("o3", "O₃", "#8e4ba8")]
    card('<b>Pollutants now (µg/m³)</b><div class="row">'
         + "".join(f'<div><div class="muted">{name}</div><h2>{fmt(now, key)}</h2></div>' for key, name, _ in pollutants) + "</div>")
    series = [(name, history[key], color) for key, name, color in pollutants if key in history]
    if series:
        with st.container(key="card_pollutants"):
            st.markdown("**Pollutant trends, last 24 hours**")
            chart("pollutants", history["time"], series, t)


def report(state):
    parts = [escape(p.strip()) for p in state.get("weather_report", "").split("\n\n") if p.strip()]
    if not parts:
        st.info("The report appears after the next agent run.")
        return
    _, middle, _ = st.columns([1, 3, 1])
    with middle:
        card(f'<h2>{parts[0]}</h2>' + "".join(f'<p style="font-size:1.08rem;line-height:1.75">{p}</p>' for p in parts[1:]))
