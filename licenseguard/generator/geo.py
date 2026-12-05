"""Reference geography and network data for the synthetic world."""
from __future__ import annotations

import math

# city -> (country, lat, lon, utc offset in hours)
CITIES = {
    "Pune": ("IN", 18.52, 73.86, 5.5),
    "Bengaluru": ("IN", 12.97, 77.59, 5.5),
    "Mumbai": ("IN", 19.08, 72.88, 5.5),
    "Delhi": ("IN", 28.61, 77.21, 5.5),
    "Hyderabad": ("IN", 17.39, 78.49, 5.5),
    "Chennai": ("IN", 13.08, 80.27, 5.5),
    "Noida": ("IN", 28.54, 77.39, 5.5),
    "Kolkata": ("IN", 22.57, 88.36, 5.5),
    "Ahmedabad": ("IN", 23.02, 72.57, 5.5),
    "Mathura": ("IN", 27.49, 77.67, 5.5),
    "Dubai": ("AE", 25.20, 55.27, 4.0),
    "Singapore": ("SG", 1.35, 103.82, 8.0),
    "Jakarta": ("ID", -6.21, 106.85, 7.0),
    "London": ("GB", 51.51, -0.13, 0.0),
    "Berlin": ("DE", 52.52, 13.40, 1.0),
    "Paris": ("FR", 48.86, 2.35, 1.0),
    "Amsterdam": ("NL", 52.37, 4.90, 1.0),
    "New York": ("US", 40.71, -74.01, -5.0),
    "San Francisco": ("US", 37.77, -122.42, -8.0),
    "Toronto": ("CA", 43.65, -79.38, -5.0),
    "Tokyo": ("JP", 35.68, 139.69, 9.0),
    "Sydney": ("AU", -33.87, 151.21, 10.0),
    "Sao Paulo": ("BR", -23.55, -46.63, -3.0),
}

HOME_CITY_WEIGHTS = {
    "Pune": 9, "Bengaluru": 12, "Mumbai": 9, "Delhi": 8, "Hyderabad": 7, "Chennai": 6,
    "Noida": 5, "Kolkata": 3, "Ahmedabad": 3, "Mathura": 2, "Dubai": 3, "Singapore": 4,
    "London": 5, "Berlin": 3, "Paris": 2, "Amsterdam": 2, "New York": 5, "San Francisco": 4,
    "Toronto": 2, "Tokyo": 2, "Sydney": 2, "Sao Paulo": 2, "Jakarta": 2,
}

ISP_ASNS = {
    "IN": [24560, 45609, 55836, 9829, 17488],
    "AE": [5384, 15802], "SG": [4773, 9506], "ID": [7713, 17974],
    "GB": [2856, 5089], "DE": [3320, 6805], "FR": [3215, 12322], "NL": [1136, 33915],
    "US": [7922, 7018, 701], "CA": [812, 577], "JP": [4713, 2516], "AU": [1221, 4804],
    "BR": [28573, 18881],
}

VPN_ASNS = [9009, 212238, 60068, 136787]          # commercial VPN egress networks
HOSTING_ASNS = {"Mumbai": 16509, "Singapore": 16509, "Amsterdam": 14061, "New York": 14061,
                "London": 8075, "Delhi": 132203}
VPN_EXIT_CITIES = ["Amsterdam", "London", "New York", "Singapore", "Tokyo", "Toronto", "Paris"]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))
