"""Weather from Open-Meteo (free, no API key). Results are cached for 10 minutes."""
import json
import threading
import time
import urllib.parse
import urllib.request

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
CACHE_SECONDS = 600
TIMEOUT_SECONDS = 12

# WMO weather code -> (description, icon)
CODES = {
    0: ("clear sky", "☀️"), 1: ("mostly clear", "🌤️"), 2: ("partly cloudy", "⛅"), 3: ("overcast", "☁️"),
    45: ("foggy", "🌫️"), 48: ("foggy", "🌫️"),
    51: ("light drizzle", "🌦️"), 53: ("drizzle", "🌦️"), 55: ("heavy drizzle", "🌧️"),
    56: ("freezing drizzle", "🌧️"), 57: ("freezing drizzle", "🌧️"),
    61: ("light rain", "🌦️"), 63: ("rain", "🌧️"), 65: ("heavy rain", "🌧️"),
    66: ("freezing rain", "🌧️"), 67: ("freezing rain", "🌧️"),
    71: ("light snow", "🌨️"), 73: ("snow", "🌨️"), 75: ("heavy snow", "❄️"), 77: ("snow grains", "🌨️"),
    80: ("light showers", "🌦️"), 81: ("showers", "🌧️"), 82: ("violent showers", "⛈️"),
    85: ("snow showers", "🌨️"), 86: ("heavy snow showers", "❄️"),
    95: ("thunderstorms", "⛈️"), 96: ("thunderstorms with hail", "⛈️"), 99: ("thunderstorms with hail", "⛈️"),
}

_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()


class WeatherError(Exception):
    pass


def _get(url: str, params: dict) -> dict:
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={"User-Agent": "jarvis-assistant"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
        return json.loads(resp.read().decode("utf-8"))


def geocode(city: str) -> tuple[float, float, str]:
    data = _get(GEOCODE_URL, {"name": city, "count": 1, "language": "en", "format": "json"})
    results = data.get("results") or []
    if not results:
        raise WeatherError(f"I couldn't find a place called '{city}'.")
    place = results[0]
    label = place["name"] + (f", {place['country']}" if place.get("country") else "")
    return float(place["latitude"]), float(place["longitude"]), label


def get_weather(city: str = "", lat: float | None = None, lon: float | None = None, place: str = "") -> dict:
    """Current conditions and today's range for a city name or coordinates."""
    if lat is None or lon is None:
        if not city.strip():
            raise WeatherError("No location set.")
        key = "city:" + city.strip().lower()
    else:
        key = f"geo:{round(lat, 2)},{round(lon, 2)}"
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]
    try:
        if lat is None or lon is None:
            lat, lon, place = geocode(city)
        data = _get(FORECAST_URL, {
            "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 1,
            "current": "temperature_2m,apparent_temperature,weather_code,is_day,wind_speed_10m,relative_humidity_2m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
        })
    except WeatherError:
        raise
    except Exception as e:
        with _lock:
            stale = _cache.get(key)
        if stale:                       # the service is busy or down: show the last good reading rather than nothing
            return {**stale[1], "stale": True}
        busy = "429" in str(e) or "limit" in str(e).lower()
        raise WeatherError("The weather service is busy right now. Try again in a little while." if busy
                           else f"The weather service didn't answer ({type(e).__name__}).") from e
    current, daily = data["current"], data["daily"]
    code = int(current.get("weather_code", 0))
    description, icon = CODES.get(code, ("unsettled", "🌡️"))
    result = {
        "place": place or "Your location",
        "temp": round(current["temperature_2m"]), "feels": round(current["apparent_temperature"]),
        "condition": description, "icon": icon, "code": code, "is_day": bool(current.get("is_day", 1)),
        "humidity": current.get("relative_humidity_2m"), "wind": round(current.get("wind_speed_10m", 0)),
        "high": round(daily["temperature_2m_max"][0]), "low": round(daily["temperature_2m_min"][0]),
        "rain_chance": daily["precipitation_probability_max"][0], "updated": time.time(),
    }
    with _lock:
        _cache[key] = (time.time(), result)
    return result


def spoken(w: dict) -> str:
    where = "where you are" if w["place"] == "Your location" else "in " + w["place"].split(",")[0]
    text = (f"It's {w['temp']} degrees and {w['condition']} {where}, "
            f"with a high of {w['high']} and a low of {w['low']}.")
    if w.get("rain_chance") and w["rain_chance"] >= 40:
        text += f" There's a {w['rain_chance']} percent chance of rain, so you may want an umbrella."
    return text
