"""Open-Meteo weather data fetcher for CropSense.

This module fetches current temperature (°C) and relative humidity (%)
for a GPS coordinate using the free Open-Meteo API. No API key is required.
"""

from typing import Optional

import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT_SECONDS = 8


def get_weather(lat: float, lon: float) -> Optional[dict]:
    """Fetch current temperature and humidity for a GPS coordinate.

    Calls the Open-Meteo forecast API with the 'current' parameter to
    retrieve real-time temperature_2m and relative_humidity_2m values.

    Args:
        lat: Latitude of the field location (WGS84).
        lon: Longitude of the field location (WGS84).

    Returns:
        Dictionary with keys:
            - "temperature_2m": float (degrees Celsius)
            - "relative_humidity_2m": float (percentage 0-100)
        Returns None if the API call fails or times out.
    """
    try:
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m",
            "timezone": "auto",
        }

        response = requests.get(
            OPEN_METEO_URL,
            params=params,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()

        data = response.json()
        current = data.get("current", {})

        temperature = current.get("temperature_2m")
        humidity = current.get("relative_humidity_2m")

        if temperature is None or humidity is None:
            return None

        return {
            "temperature_2m": float(temperature),
            "relative_humidity_2m": float(humidity),
        }

    except (requests.exceptions.RequestException, KeyError, ValueError):
        return None
