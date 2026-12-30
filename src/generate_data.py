"""Create a synthetic, imbalanced transaction dataset (no real customer data)."""
from pathlib import Path

import numpy as np
import pandas as pd


def generate(n=50_000, fraud_rate=0.02, seed=42):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    f = y == 1

    def pick(normal, fraud):
        return np.where(f, fraud, normal)

    df = pd.DataFrame({
        "amount": pick(rng.lognormal(6.5, 1.0, n), rng.lognormal(7.8, 1.2, n)).round(2),
        "hour": pick(rng.normal(14, 4.5, n) % 24, rng.normal(2, 5, n) % 24).astype(int),
        "distance_from_home_km": pick(rng.exponential(12, n), rng.exponential(90, n)).round(1),
        "amount_to_usual_ratio": pick(rng.lognormal(0, 0.5, n), rng.lognormal(1.0, 0.8, n)).round(2),
        "transactions_last_24h": pick(rng.poisson(2, n), rng.poisson(5, n)),
        "is_online": (rng.random(n) < pick(0.35, 0.75)).astype(int),
        "chip_or_pin_used": (rng.random(n) < pick(0.70, 0.25)).astype(int),
        "is_foreign": (rng.random(n) < pick(0.04, 0.35)).astype(int),
        "Class": y,
    })
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "transactions.csv"
    out.parent.mkdir(exist_ok=True)
    generate().to_csv(out, index=False)
    print(f"Saved {out}")
