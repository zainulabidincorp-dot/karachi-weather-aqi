from karachi_forecast.domain.epa_aqi import aqi_category, compute_us_epa_aqi, pollutant_subindex


def test_pm25_epa_breakpoints():
    assert pollutant_subindex("pm2_5", 0.0) == 0.0
    good = pollutant_subindex("pm2_5", 9.0)
    assert good == 50.0
    moderate = pollutant_subindex("pm2_5", 22.0)
    assert 51.0 <= moderate <= 100.0
    unhealthy = pollutant_subindex("pm2_5", 80.0)
    assert 151.0 <= unhealthy <= 200.0
    hazardous = pollutant_subindex("pm2_5", 600.0)
    assert hazardous == 500.0


def test_composite_aqi_uses_max_subindex():
    aqi = compute_us_epa_aqi({"pm2_5": 5.0, "pm10": 300.0, "no2": None})
    assert aqi is not None
    assert 150.0 <= aqi <= 200.0


def test_aqi_category_labels():
    assert aqi_category(35)[0] == "Good"
    assert aqi_category(78)[0] == "Moderate"
    assert aqi_category(125)[0] == "Unhealthy for Sensitive Groups"
    assert aqi_category(175)[0] == "Unhealthy"
    assert aqi_category(250)[0] == "Very Unhealthy"
    assert aqi_category(350)[0] == "Hazardous"
