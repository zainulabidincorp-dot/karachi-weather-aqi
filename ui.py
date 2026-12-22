"""Presentation layer: theme, weather backdrop, and overview cards."""
from base64 import b64encode
from html import escape
import random

import pandas as pd
import plotly.graph_objects as go
import requests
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
.st-key-card_nav [data-testid="stMarkdownContainer"] p{{margin:0;font-weight:600;}}
.brand{{font-size:1.1rem;font-weight:800;}}
.hero{{padding:26px 4px 18px;min-height:150px;background:url("{skyline(t['accent'])}") right bottom/62% 100% no-repeat;}}
.title{{font-size:2.8rem;font-weight:800;line-height:1.15;}}
.val{{font-size:1.45rem;font-weight:800;}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(78px,1fr));gap:8px;margin-top:10px;}}
.grid>div{{text-align:center;border-radius:12px;padding:10px 4px;}}
.bar{{height:7px;border-radius:7px;background:{t['grid']};margin-top:8px;}}
.bar span{{display:block;height:7px;border-radius:7px;}}
.sky{{position:fixed;inset:0;pointer-events:none;overflow:hidden;z-index:0;}}
.sky i{{position:absolute;top:-10vh;animation:fall linear infinite;}}
.rain i{{width:1.5px;height:22px;background:#4f86c6;opacity:.5;}}
.snow i{{width:7px;height:7px;border-radius:50%;background:#fff;box-shadow:0 0 4px #9ab;}}
.haze{{position:fixed;inset:-20%;pointer-events:none;background:radial-gradient(ellipse at 30% 60%,rgba(176,145,105,.45),transparent 60%),radial-gradient(ellipse at 75% 30%,rgba(150,140,125,.4),transparent 55%);animation:drift 26s ease-in-out infinite alternate;}}
@keyframes fall{{to{{transform:translate(-4vw,115vh);}}}}
@keyframes drift{{to{{transform:translateX(9%);}}}}
@media (prefers-reduced-motion:reduce){{.sky,.haze{{animation:none}}.sky i{{display:none}}}}
[data-testid="stAppViewContainer"] *:not([data-testid="stIconMaterial"]){{font-family:'Plus Jakarta Sans',sans-serif!important;}}
[data-testid="stMainBlockContainer"] :is(div,span,p,label,b,h1,h2,h3,summary):not(.badge):not([style*="color"]){{color:{t['text']};}}
[data-testid="stMainBlockContainer"] .muted{{color:{t['muted']};}}
[data-testid="stHeader"] :is(button,a,span,svg){{color:{t['text']};}}
[data-testid="stAlertContainer"]{{background:{t['card']};border-left:5px solid #e06c12;border-radius:14px;}}
.brand{{display:flex;align-items:center;gap:10px;font-size:1.3rem;font-weight:800;}}
.meta{{display:flex;align-items:center;justify-content:flex-end;gap:8px;font-size:.85rem;font-weight:600;line-height:1.35;}}
.label{{display:flex;align-items:center;gap:8px;}}
.alert{{display:flex;gap:12px;align-items:center;border-left:5px solid #e06c12;}}
.fx{{position:fixed;inset:0;overflow:hidden;pointer-events:none;z-index:-1;}}
.fx i{{position:absolute;display:block;animation:linear infinite;}}
.cloud i{{left:-35vw;width:30vw;height:9vw;border-radius:50%;background:#fff;filter:blur(30px);opacity:.55;animation-name:across;}}
.wind i{{left:-20vw;width:13vw;height:2px;background:linear-gradient(90deg,transparent,{t['accent']},transparent);opacity:.45;animation-name:across;}}
.dust i{{width:5px;height:5px;border-radius:50%;background:#b08a55;opacity:.55;animation-name:float;animation-direction:alternate;}}
.stars i{{width:3px;height:3px;border-radius:50%;background:#fff;animation:twinkle ease-in-out infinite alternate;}}
@keyframes across{{to{{transform:translateX(170vw);}}}}
@keyframes float{{to{{transform:translate(7vw,-9vh);}}}}
@keyframes twinkle{{from{{opacity:.15;}}to{{opacity:.9;}}}}
@media (prefers-reduced-motion:reduce){{.fx i{{animation:none!important}}}}
</style>""", unsafe_allow_html=True)
    return t


def sun_phase(now):
    clock = pd.Timestamp.now(tz="Asia/Karachi")
    if has(now, "sunrise"):
        rise, fall = (pd.Timestamp(now[k]).tz_localize("Asia/Karachi") for k in ("sunrise", "sunset"))
    else:
        rise, fall = clock.normalize() + pd.Timedelta(hours=7), clock.normalize() + pd.Timedelta(hours=18)
    window = pd.Timedelta(minutes=40)
    if abs(clock - rise) <= window:
        return "sunrise"
    if abs(clock - fall) <= window:
        return "sunset"
    return "day" if rise < clock < fall else "night"


def backdrop(now):
    rng = random.Random(7)

    def layer(kind, count, style):
        return f'<div class="fx {kind}">' + "".join(f'<i style="{style()}"></i>' for _ in range(count)) + "</div>"

    def spot(low, high):
        duration = rng.uniform(low, high)
        return f"top:{rng.uniform(0, 95):.0f}%;animation-duration:{duration:.1f}s;animation-delay:-{rng.uniform(0, duration):.1f}s"

    rain = now.get("precipitation_mm", 0) > 0.1
    wind = now.get("wind_speed_kmh", 0)
    layers = ""
    if sun_phase(now) == "night":
        layers += layer("stars", 35, lambda: f"left:{rng.uniform(0, 100):.0f}%;{spot(1.5, 4)}")
    if now.get("cloud_cover_pct", 0) > 20:
        layers += layer("cloud", 5, lambda: spot(45, 90))
    if now.get("aqi", 0) > 50:
        layers += layer("dust", 45 if now["aqi"] > 100 else 22, lambda: f"left:{rng.uniform(0, 100):.0f}%;{spot(5, 12)}")
    if wind > 3:
        speed = max(3, 70 / wind)
        layers += layer("wind", 10, lambda: spot(speed, speed * 1.8))
    if now.get("aqi", 0) > 100:
        layers += f'<div class="haze" style="z-index:-1;opacity:{1 if now["aqi"] > 150 else .55}"></div>'
    cold = has(now, "temperature_c") and now["temperature_c"] <= 10
    if rain or cold:
        drops = lambda: f"left:{rng.uniform(0, 104):.0f}%;{spot(.7, 1.3) if rain else spot(7, 13)}"
        layers += f'<div class="sky {"rain" if rain else "snow"}" style="z-index:-1">' + "".join(f'<i style="{drops()}"></i>' for _ in range(50)) + "</div>"
    st.markdown(layers, unsafe_allow_html=True)


def uri(svg):
    return "data:image/svg+xml;base64," + b64encode(svg.encode()).decode()


def skyline(color):
    rng = random.Random(3)
    blocks = "".join(f'<rect x="{x}" y="{200 - h}" width="{rng.randint(16, 34)}" height="{h}"/>'
                     for x, h in ((x, rng.randint(35, 165)) for x in range(0, 800, 27)))
    return uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 200" preserveAspectRatio="xMaxYMax slice" fill="{color}" opacity=".16">{blocks}</svg>')


def icon(sky, phase):
    cloud = '<path d="M20 52h28a11 11 0 0 0 1-22 15 15 0 0 0-29 3 9.5 9.5 0 0 0 0 19z" fill="#aebfda"/>'
    sun = '<g stroke="#f2a922" stroke-width="3.5" stroke-linecap="round"><circle cx="32" cy="32" r="12" fill="#f6bd38"/><path d="M32 7v7M32 50v7M7 32h7M50 32h7M14 14l5 5M45 45l5 5M50 14l-5 5M19 45l-5 5"/></g>'
    moon = '<path d="M40 10a23 23 0 1 0 14 36 19 19 0 0 1-14-36z" fill="#8ea6e0"/>'
    horizon = ('<path d="M16 44a16 16 0 0 1 32 0z" fill="#f6a23a"/><g stroke="#f2a922" stroke-width="3.5" stroke-linecap="round">'
               '<path d="M6 44h52M14 53h36M32 14v9M12 26l6 6M52 26l-6 6"/></g>')
    orb = moon if phase == "night" else sun
    small = f'<g transform="translate(18 -4) scale(.72)">{orb}</g>'
    if sky == "Rain":
        shape = cloud + '<path d="M24 56l-3 7M35 56l-3 7M46 56l-3 7" stroke="#4f86c6" stroke-width="3"/>'
    elif sky in ("Cloudy", "Partly cloudy"):
        shape = small + cloud
    else:
        shape = horizon if phase in ("sunrise", "sunset") else orb
    return uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">{shape}</svg>')


GLYPHS = {
    "logo": "M3 8h11a3 3 0 1 0-3-3M3 12h16a3 3 0 1 1-3 3M3 16h7a2.5 2.5 0 1 1-2.5 2.5",
    "pin": "M12 21s-7-6.2-7-11.5a7 7 0 0 1 14 0C19 14.8 12 21 12 21zM12 7a2.5 2.5 0 1 0 .1 0",
    "user": "M12 4a4 4 0 1 0 .1 0M4 21c1-5 4-7 8-7s7 2 8 7",
    "drop": "M12 3s6 7 6 11a6 6 0 0 1-12 0c0-4 6-11 6-11z",
    "wind": "M3 8h10a3 3 0 1 0-3-3M3 12h15a3 3 0 1 1-3 3M3 16h8",
    "temp": "M10 14V5a2 2 0 0 1 4 0v9a4 4 0 1 1-4 0z",
    "uv": "M12 8a4 4 0 1 0 .1 0M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2",
    "trend": "M3 17l6-6 4 4 8-9M15 6h6v6",
    "calendar": "M4 6h16v15H4zM4 10h16M8 3v5M16 3v5",
    "layers": "M12 3l9 5-9 5-9-5zM3 13l9 5 9-5",
    "alert": "M12 3l10 18H2zM12 10v5M12 18v.5",
}


def glyph(name, color="#4f86d9", size=20):
    return (f'<img width="{size}" height="{size}" src="' + uri(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round"><path d="{GLYPHS[name]}"/></svg>') + '">')


def heading(name, text):
    return f'<div class="label">{glyph(name)}<b>{text}</b></div>'


def gauge(aqi):
    import math
    angle = math.pi * (1 - min(aqi, 300) / 300)
    x, y = 100 + 80 * math.cos(angle), 100 - 80 * math.sin(angle)
    return uri('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 112"><defs><linearGradient id="g">'
               '<stop offset="0" stop-color="#2e9e5b"/><stop offset=".33" stop-color="#e5b100"/><stop offset=".55" stop-color="#ee7b22"/>'
               '<stop offset="1" stop-color="#d93650"/></linearGradient></defs>'
               '<path d="M20 100A80 80 0 0 1 180 100" fill="none" stroke="url(#g)" stroke-width="18" stroke-linecap="round"/>'
               f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="#fff" stroke="#14233f" stroke-width="4"/></svg>')


@st.cache_data(ttl=900, show_spinner=False)
def live_conditions():
    """Recent and next-day hourly readings for Karachi from Open-Meteo (keyless)."""
    base = {"latitude": 24.8607, "longitude": 67.0011, "timezone": "Asia/Karachi", "past_days": 1, "forecast_days": 2}
    names = {"temperature_2m": "temperature_c", "relative_humidity_2m": "humidity_pct", "apparent_temperature": "heat_index_c",
             "precipitation": "precipitation_mm", "cloud_cover": "cloud_cover_pct", "wind_speed_10m": "wind_speed_kmh",
             "wind_direction_10m": "wind_direction_deg", "uv_index": "uv_index", "us_aqi": "aqi", "pm2_5": "pm2_5",
             "pm10": "pm10", "carbon_monoxide": "co", "nitrogen_dioxide": "no2", "ozone": "o3"}
    keys = list(names)
    frames = []
    try:
        for url, fields in (("https://api.open-meteo.com/v1/forecast", keys[:8]),
                            ("https://air-quality-api.open-meteo.com/v1/air-quality", keys[8:])):
            extra = {"daily": "sunrise,sunset"} if "temperature_2m" in fields else {}
            resp = requests.get(url, params={**base, **extra, "hourly": ",".join(fields)}, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            frames.append(pd.DataFrame(data["hourly"]).set_index("time"))
            if extra:
                sun = pd.DataFrame(data["daily"]).set_index("time")
    except (requests.RequestException, KeyError, ValueError):
        return pd.DataFrame()
    out = frames[0].join(frames[1]).rename(columns=names)
    for col in ("sunrise", "sunset"):
        out[col] = out.index.str[:10].map(sun[col])
    out.index = pd.to_datetime(out.index).tz_localize("Asia/Karachi")
    return out


def card(body):
    st.markdown(f'<div class="card">{body}</div>', unsafe_allow_html=True)


def hero():
    st.markdown('<div class="card" style="display:none"></div><div class="hero"><div class="title">Karachi Air &amp; Weather</div>'
                '<div>Air quality, current weather and 24-hour forecasts for a healthier day.</div></div>', unsafe_allow_html=True)


def chart(key, x, series, t, height=250, markers=False):
    fig = go.Figure()
    for name, y, color in series:
        dots = dict(size=8, color=[band(v)[1] if pd.notna(v) else color for v in y]) if markers else dict(size=5)
        fig.add_scatter(x=x, y=y, name=name, mode="lines+markers", marker=dots, line=dict(width=2.5, shape="spline", color=color),
                        fill="tozeroy" if len(series) == 1 else None,
                        fillcolor="rgba(90,140,220,.14)" if len(series) == 1 else None)
    fig.update_layout(height=height, margin=dict(l=40, r=10, t=10, b=35), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=t["text"], size=11), hovermode="x unified",
                      showlegend=len(series) > 1, legend=dict(orientation="h", y=1.18))
    fig.update_yaxes(gridcolor=t["grid"], automargin=True)
    fig.update_xaxes(showgrid=False, tickformat="%I %p", automargin=True)
    st.plotly_chart(fig, width="stretch", key=key, theme=None, config={"displayModeBar": False})


def overview(now, trend, wide, t):
    left, right = st.columns([1, 1.9])
    with left:
        if has(now, "aqi"):
            label, color = band(now["aqi"])
            advice = ("Enjoy outdoor activity." if now["aqi"] <= 50 else "Unusually sensitive people should take it easy." if now["aqi"] <= 100
                      else "Sensitive groups should limit long outdoor activity." if now["aqi"] <= 150 else "Everyone should reduce outdoor exertion.")
            card(f'<div class="row" style="flex-wrap:nowrap;min-height:128px"><img src="{gauge(now["aqi"])}" width="45%">'
                 f'<div style="flex:1"><div class="muted">Current AQI</div><div class="big">{now["aqi"]:.0f}</div>'
                 f'<span class="badge" style="background:{color}">{label}</span><div class="muted">{advice}</div></div></div>')
        else:
            card("Current AQI is unavailable.")
    with right:
        cloud = now.get("cloud_cover_pct", 0)
        sky = "Rain" if now.get("precipitation_mm", 0) > 0.1 else "Cloudy" if cloud > 60 else "Partly cloudy" if cloud > 25 else "Clear"
        compass = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        bearing = compass[int((now["wind_direction_deg"] + 22.5) // 45) % 8] if has(now, "wind_direction_deg") else ""
        stats = [("drop", "Humidity", fmt(now, "humidity_pct", "%")), ("wind", "Wind", fmt(now, "wind_speed_kmh", " km/h ") + bearing),
                 ("temp", "Feels like", fmt(now, "heat_index_c", "°C")), ("uv", "UV index", fmt(now, "uv_index", "", 1))]
        card(f'<div style="min-height:128px"><b>Weather now</b><div class="row"><img src="{icon(sky, sun_phase(now))}" width="92">'
             f'<div><div class="big">{fmt(now, "temperature_c", "°C")}</div>{sky}</div>'
             + "".join(f'<div><div class="label muted">{glyph(g, size=16)}{a}</div><div class="val">{b}</div></div>' for g, a, b in stats) + "</div></div>")

    if "aqi" in wide:
        aqi = wide["aqi"].dropna()
        left, right = st.columns(2)
        with left, st.container(key="card_aqi"):
            st.markdown(heading("trend", "AQI prediction, next 24 hours"), unsafe_allow_html=True)
            chart("aqi", aqi.index, [("AQI", aqi, t["accent"])], t, 235, markers=True)
        with right:
            tiles = "".join(f'<div style="background:{band(v)[1]}20"><b>{ts:%I %p}</b><div class="val" style="color:{band(v)[1]}">{v:.0f}</div>'
                            f'<div style="font-size:.72rem;color:{band(v)[1]}">{band(v)[0].replace("Unhealthy for sensitive groups", "Sensitive")}</div></div>'
                            for ts, v in aqi.iloc[::3].items())
            card(f'<div style="min-height:262px">{heading("calendar", "Predictive AQI forecast")}<div class="grid" style="grid-template-columns:repeat(4,1fr)">{tiles}</div></div>')
    else:
        st.info("No forecast yet. It appears after the next hourly pipeline run.")

    pollutants = [("pm2_5", "PM2.5", "#d93650", 150, 1), ("pm10", "PM10", "#e06c12", 250, 1), ("co", "CO", "#2e9e5b", 10000, 1000),
                  ("no2", "NO₂", "#2f7be0", 200, 1), ("o3", "O₃", "#8e4ba8", 180, 1)]
    left, right = st.columns(2)
    with left:
        tiles = "".join(
            f'<div style="background:{color}14"><b>{name}</b><div class="val">{fmt({key: now[key] / div} if has(now, key) else {}, key, "", 1 if div > 1 else 0)}</div>'
            f'<div class="muted">{"mg/m³" if div > 1 else "µg/m³"}</div><div class="bar"><span style="width:{min(now.get(key, 0) / limit, 1) * 100:.0f}%;background:{color}"></span></div></div>'
            for key, name, color, limit, div in pollutants)
        card(f'<div style="min-height:262px">{heading("layers", "Pollutant breakdown, current")}<div class="grid">{tiles}</div></div>')
    with right, st.container(key="card_pollutants"):
        st.markdown(heading("trend", "Pollutant trends, next 24 hours (Open-Meteo)"), unsafe_allow_html=True)
        series = [(name, trend[key], color) for key, name, color, _, div in pollutants if key in trend and div == 1]
        if series:
            chart("pollutants", trend.index, series, t, 235)
        else:
            st.caption("Trend data is unavailable right now.")

    metrics = [("temperature_c", "Temperature (°C)"), ("humidity_pct", "Humidity (%)"),
               ("rain_probability_pct", "Rain chance (%)"), ("precipitation_mm", "Precipitation (mm)"),
               ("uv_index", "UV index"), ("wind_speed_kmh", "Wind (km/h)")]
    for i, col in enumerate(st.columns(3) + st.columns(3)):
        key, title = metrics[i]
        if key in wide:
            with col, st.container(key=f"card_{key}"):
                st.markdown(heading({"temperature_c": "temp", "humidity_pct": "drop", "uv_index": "uv", "wind_speed_kmh": "wind"}.get(key, "drop"), title), unsafe_allow_html=True)
                chart(key, wide.index, [(title, wide[key], t["accent"])], t, 170)


def report(state):
    parts = [escape(p.strip()) for p in state.get("weather_report", "").split("\n\n") if p.strip()]
    if not parts:
        st.info("The report appears after the next agent run.")
        return
    _, middle, _ = st.columns([1, 3, 1])
    with middle:
        card(f'<h2>{parts[0]}</h2>' + "".join(f'<p style="font-size:1.08rem;line-height:1.75">{p}</p>' for p in parts[1:]))
