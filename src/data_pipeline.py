@'
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_urban_data(
    num_zones: int = 4,
    num_hours: int = 168,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate hourly urban carbon emission, traffic load, and wind dispersal data."""
    rng = np.random.default_rng(seed)
    rows = []

    for hour in range(num_hours):
        day = hour // 24
        hour_of_day = hour % 24
        # Rush-hour traffic peaks around 08:00-10:00 and 17:00-20:00
        rush_factor = 1.0 + 0.45 * np.exp(-((hour_of_day - 9) ** 2) / 6.0)
        rush_factor += 0.40 * np.exp(-((hour_of_day - 18.5) ** 2) / 7.0)
        wind_speed = float(np.clip(rng.normal(loc=12.0, scale=4.0), 1.5, 30.0))
        wind_direction_deg = float(rng.uniform(0.0, 360.0))

        for zone_id in range(num_zones):
            zone_weight = 0.85 + 0.15 * zone_id
            traffic_index = float(np.clip(rng.normal(65.0, 12.0) * rush_factor * zone_weight, 10.0, 200.0))
            base_emission_kt = round(traffic_index * 0.18 + float(rng.uniform(2.0, 6.0)), 3)
            ambient_carbon_ppm = round(
                float(np.clip(390.0 + base_emission_kt * 2.4 - wind_speed * 1.1 + rng.normal(0, 4.0), 360.0, 750.0)),
                2,
            )
            rows.append(
                {
                    "hour_index": hour,
                    "day": day,
                    "hour_of_day": hour_of_day,
                    "zone_id": f"zone_{zone_id}",
                    "traffic_index": round(traffic_index, 2),
                    "wind_speed_kmh": round(wind_speed, 2),
                    "wind_direction_deg": round(wind_direction_deg, 1),
                    "base_emission_kt": base_emission_kt,
                    "ambient_carbon_ppm": ambient_carbon_ppm,
                }
            )

    return pd.DataFrame(rows)


def build_dispersal_matrix(num_zones: int = 4, coupling: float = 0.05) -> np.ndarray:
    """Create a symmetric zone-to-zone carbon spillover matrix with zero diagonal."""
    matrix = np.full((num_zones, num_zones), coupling, dtype=np.float32)
    np.fill_diagonal(matrix, 0.0)
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed EcoTwin urban dataset")
    parser.add_argument("--num-zones", type=int, default=4)
    parser.add_argument("--num-hours", type=int, default=168)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="data/processed")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_urban_data(
        num_zones=args.num_zones,
        num_hours=args.num_hours,
        seed=args.seed,
    )
    csv_path = out_dir / "urban_carbon_hourly.csv"
    df.to_csv(csv_path, index=False)

    matrix = build_dispersal_matrix(num_zones=args.num_zones)
    meta = {
        "num_zones": args.num_zones,
        "num_hours": args.num_hours,
        "rows": int(len(df)),
        "dispersal_matrix": matrix.tolist(),
    }
    meta_path = out_dir / "environment_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved {len(df)} rows to {csv_path} and metadata to {meta_path}")


if __name__ == "__main__":
    main()
'@ | Set-Content -Path src\data_pipeline.py -Encoding UTF8