"""Net-return optimisation: rank markets by profit, not by price."""
import math

import pandas as pd

REQUIRED = ["market", "price_per_quintal", "distance_km"]


def compute_net_returns(markets, quantity_q, truck_capacity_q=100.0, truck_rate_per_km=30.0,
                        default_fee_pct=1.0, default_handling_per_q=10.0):
    """
    Gross Revenue = quantity x price per quintal
    Transport     = trucks needed x distance x rate per km   (trucks = ceil(qty / capacity))
    Other costs   = market fee (% of gross revenue) + handling/loading (Rs per quintal x qty)
    Net Return    = Gross Revenue - Transport - Other costs

    The default rates are ASSUMPTIONS, not measured values. Replace them with local quotes.
    Optional per-market columns: market_fee_pct, handling_cost_per_q.
    """
    miss = [c for c in REQUIRED if c not in markets.columns]
    if miss:
        raise ValueError(f"Market table is missing columns: {miss}")
    if quantity_q <= 0:
        raise ValueError("Expected quantity must be positive.")
    df = markets.copy()
    fee = df["market_fee_pct"] if "market_fee_pct" in df else default_fee_pct
    hand = df["handling_cost_per_q"] if "handling_cost_per_q" in df else default_handling_per_q
    trucks = math.ceil(quantity_q / truck_capacity_q)

    df["quantity_q"] = quantity_q
    df["gross_revenue"] = quantity_q * df["price_per_quintal"]
    df["trucks"] = trucks
    df["transport_cost"] = trucks * df["distance_km"] * truck_rate_per_km
    df["other_costs"] = df["gross_revenue"] * fee / 100.0 + quantity_q * hand
    df["net_return"] = df["gross_revenue"] - df["transport_cost"] - df["other_costs"]
    df["net_per_quintal"] = df["net_return"] / quantity_q
    df = df.sort_values("net_return", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    return df


def summarise(ranked):
    best = ranked.iloc[0]
    top_price = ranked.loc[ranked["price_per_quintal"].idxmax()]
    msg = (f"Best market by NET RETURN: {best['market']} "
           f"(Rs {best['net_return']:,.0f}, Rs {best['net_per_quintal']:,.0f}/quintal).")
    if top_price["market"] != best["market"]:
        gap = best["net_return"] - top_price["net_return"]
        msg += (f" The highest-PRICE market ({top_price['market']}, Rs {top_price['price_per_quintal']:,.0f}/q) "
                f"gives Rs {gap:,.0f} less after costs.")
    return msg


def scenario_check(markets, q_low, q_mid, q_high, **kw):
    """Does the best market change if the yield turns out lower/higher than predicted?"""
    rows = []
    for name, q in [("low yield", q_low), ("predicted", q_mid), ("high yield", q_high)]:
        r = compute_net_returns(markets, max(q, 0.01), **kw).iloc[0]
        rows.append({"scenario": name, "quantity_q": round(q, 1),
                     "best_market": r["market"], "net_return": round(r["net_return"])})
    return pd.DataFrame(rows)
