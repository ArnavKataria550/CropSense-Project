"""Google Earth Engine NDVI fetcher for CropSense.

This module fetches the Normalized Difference Vegetation Index (NDVI) for a
given GPS coordinate from the most recent Sentinel-2 SR Harmonized image
available within the past 30 days. It uses the GEE Python API and is designed
to gracefully handle authentication failures, timeouts, and API errors.
"""

import threading
from datetime import datetime, timezone
from typing import Optional

import ee

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GEE_TIMEOUT_SECONDS = 10
CLOUD_COVER_MAX = 20
SENTINEL_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
NDVI_BAND_NIR = "B8"
NDVI_BAND_RED = "B4"
REDUCER_SCALE_METERS = 10


def _initialize_gee() -> bool:
    """Attempt to initialize the GEE API.

    Returns:
        True if initialization succeeded, False otherwise.
    """
    try:
        ee.Initialize()
        return True
    except Exception:
        try:
            ee.Authenticate()
            ee.Initialize()
            return True
        except Exception:
            return False


def get_ndvi(lat: float, lon: float, days_back: int = 30) -> Optional[float]:
    """Fetch mean NDVI for a GPS coordinate from Sentinel-2 imagery.

    Uses the most recent cloud-free (<20%) Sentinel-2 SR Harmonized image
    within the specified lookback window. The function has a 10-second
    timeout to prevent blocking the UI.

    Args:
        lat: Latitude of the field location (WGS84).
        lon: Longitude of the field location (WGS84).
        days_back: Number of days to look back for imagery (default: 30).

    Returns:
        NDVI value as a float in [-1.0, 1.0], or None if the fetch fails
        for any reason (timeout, no imagery, auth failure, etc.).
    """
    result_container: list[float | None] = [None]

    def _fetch() -> None:
        """Inner function to run the GEE query (executed in a thread)."""
        try:
            if not _initialize_gee():
                return

            point = ee.Geometry.Point([lon, lat])
            end_date = ee.Date(datetime.now(timezone.utc).isoformat())
            start_date = end_date.advance(-days_back, "day")

            # Query Sentinel-2 collection
            collection = (
                ee.ImageCollection(SENTINEL_COLLECTION)
                .filterBounds(point)
                .filterDate(start_date, end_date)
                .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_COVER_MAX))
                .sort("system:time_start", False)
            )

            # Get most recent image
            image = collection.first()

            # Compute NDVI = (B8 - B4) / (B8 + B4)
            ndvi_image = image.normalizedDifference([NDVI_BAND_NIR, NDVI_BAND_RED])

            # Extract mean NDVI at the point
            ndvi_value = (
                ndvi_image.reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=point,
                    scale=REDUCER_SCALE_METERS,
                )
                .get("nd")
                .getInfo()
            )

            if ndvi_value is not None:
                result_container[0] = float(ndvi_value)

        except Exception:
            # Catch all exceptions — return None on any failure
            pass

    try:
        # Run the fetch in a thread with timeout
        thread = threading.Thread(target=_fetch, daemon=True)
        thread.start()
        thread.join(timeout=GEE_TIMEOUT_SECONDS)

        return result_container[0]

    except Exception:
        return None
