"""EXIF date + GPS extraction and (optional, cached, rate-limited) reverse geocoding."""
import os
from datetime import datetime
from functools import lru_cache
from PIL import Image
from config import GEOCODE

EXIF_IFD, GPS_IFD = 0x8769, 0x8825


def read_exif(path):
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            return dict(exif), dict(exif.get_ifd(EXIF_IFD)), dict(exif.get_ifd(GPS_IFD))
    except Exception as e:
        print(f"EXIF error for {path}: {e}")
        return {}, {}, {}


def get_date(path, base, exif_ifd):
    """Date taken from EXIF, falling back to the file's modified time."""
    for raw in (exif_ifd.get(36867), base.get(306)):  # DateTimeOriginal, DateTime
        if raw:
            try:
                dt = datetime.strptime(str(raw).strip()[:19], "%Y:%m:%d %H:%M:%S")
                return dt.year, dt.month, dt.day
            except ValueError:
                continue
    dt = datetime.fromtimestamp(os.stat(path).st_mtime)
    return dt.year, dt.month, dt.day


def _deg(value):
    d, m, s = (float(x) for x in value)
    return d + m / 60 + s / 3600


def get_gps(gps):
    try:
        if 2 in gps and 4 in gps:
            lat, lon = _deg(gps[2]), _deg(gps[4])
            if str(gps.get(1, "N")).upper().startswith("S"):
                lat = -lat
            if str(gps.get(3, "E")).upper().startswith("W"):
                lon = -lon
            return lat, lon
    except Exception as e:
        print(f"GPS parse error: {e}")
    return None, None


_geocode = None


def _get_geocoder():
    global _geocode
    if _geocode is None:
        from geopy.geocoders import Nominatim
        from geopy.extra.rate_limiter import RateLimiter
        geo = Nominatim(user_agent="ai_photo_gallery_app")
        _geocode = RateLimiter(geo.reverse, min_delay_seconds=1.1, max_retries=2, error_wait_seconds=3,
                               swallow_exceptions=True)
    return _geocode


@lru_cache(maxsize=2048)
def _reverse(lat_r, lon_r):
    loc = _get_geocoder()((lat_r, lon_r), timeout=10, language="en")
    return loc.address if loc else "Unknown location"


def get_location(lat, lon):
    if lat is None or lon is None:
        return "N/A"
    if not GEOCODE:
        return f"{lat:.4f}, {lon:.4f}"
    try:
        # round to ~100 m so photos from the same spot share one lookup
        return _reverse(round(lat, 3), round(lon, 3))
    except Exception as e:
        print(f"Geocoding error: {e}")
        return "Unknown location"
