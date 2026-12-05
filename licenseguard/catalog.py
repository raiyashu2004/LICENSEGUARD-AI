"""Product catalogue and price book.

In a real deployment this comes from the vendor's billing / CPQ system. Prices are
monthly list prices in USD.
"""
from __future__ import annotations

PRODUCTS = {
    "cad-pro": {
        "name": "CAD Pro 12",
        "license_model": "named_user",
        "unit_price_month": 100.0,       # per named seat
        "premium_upgrade_month": 45.0,   # premium module add-on per user
        "features_standard": ["core.modeling", "core.drafting", "core.assembly", "render.basic", "sim.basic"],
        "features_premium": ["sim.cfd_solver", "render.photoreal"],
    },
    "sim-suite": {
        "name": "SimSuite 5",
        "license_model": "floating",
        "unit_price_month": 250.0,       # per concurrent seat
        "premium_upgrade_month": 90.0,
        "features_standard": ["solver.linear", "solver.nonlinear", "mesh.auto", "post.viz"],
        "features_premium": ["solver.multiphysics"],
    },
    "render-node": {
        "name": "RenderNode 3",
        "license_model": "node_locked",
        "unit_price_month": 80.0,        # per machine
        "premium_upgrade_month": 30.0,
        "features_standard": ["render.batch", "render.queue"],
        "features_premium": ["render.gpu"],
    },
}

TRIAL = {
    "product_id": "cad-pro",
    "license_model": "trial",
    "days": 14,
    "conversion_value": 1200.0,          # value of a converted trial (annual seat)
    "expected_conversion_rate": 0.25,
    "compute_cost_per_trial": 40.0,      # cost of serving a free trial
}

PIRACY_CONVERSION_RATE = 0.15            # share of resolved infringing orgs that convert

LICENSE_MODELS = ["named_user", "floating", "node_locked", "trial"]


def entitled_features(product_id: str, tier: str) -> set[str]:
    p = PRODUCTS[product_id]
    feats = set(p["features_standard"])
    if tier == "premium":
        feats |= set(p["features_premium"])
    return feats


def all_features(product_id: str) -> list[str]:
    p = PRODUCTS[product_id]
    return p["features_standard"] + p["features_premium"]


def annual_price(product_id: str, tier: str = "standard", seats: int = 1) -> float:
    """Compute annual list/discounted contract value (ARR) for a product, tier, and seat count."""
    p = PRODUCTS.get(product_id, PRODUCTS["cad-pro"])
    monthly = p["unit_price_month"] + (p["premium_upgrade_month"] if tier == "premium" else 0.0)
    mult = 0.15 if tier == "academic" else (0.0 if tier == "trial" else 1.0)
    return round(monthly * max(1, int(seats)) * 12.0 * mult, 2)
