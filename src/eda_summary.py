@'
import argparse
import json
from pathlib import Path
import pandas as pd

from src.data_pipeline import generate_synthetic_urban_data


def run_eda(df: pd.DataFrame) -> dict:
    """Compute summary statistics, zone averages, and peak emission hours."""
    zone_summary = (
        df.groupby("zone_id", as_index=False)
        .agg(
            mean_traffic=("traffic_index", "mean"),
            mean_emission_kt=("base_emission_kt", "mean"),
            mean_carbon_ppm=("ambient_carbon_ppm", "mean"),
            max_carbon_ppm=("ambient_carbon_ppm", "max"),
        )
        .round(3)
        .to_dict(orient="records")
    )

    hourly_peaks = (
        df.groupby("hour_of_day", as_index=False)["ambient_carbon_ppm"]
        .mean()
        .sort_values("ambient_carbon_ppm", ascending=False)
        .head(3)
        .round(2)
        .to_dict(orient="records")
    )

    wind_carbon_corr = round(
        float(df["wind_speed_kmh"].corr(df["ambient_carbon_ppm"])), 4
    )

    return {
        "rows": int(len(df)),
        "zones": int(df["zone_id"].nunique()),
        "overall_mean_carbon_ppm": round(float(df["ambient_carbon_ppm"].mean()), 2),
        "wind_carbon_correlation": wind_carbon_corr,
        "top_3_peak_hours": hourly_peaks,
        "zone_summary": zone_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA summary for EcoTwin dataset")
    parser.add_argument(
        "--input-csv", type=str, default="data/processed/urban_carbon_hourly.csv"
    )
    parser.add_argument("--output-json", type=str, default="reports/eda_summary.json")
    args = parser.parse_args()

    csv_path = Path(args.input_csv)
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = generate_synthetic_urban_data()

    summary = run_eda(df)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"EDA summary saved to {out_path}")
    print(
        f"Rows: {summary['rows']} | Mean Carbon: {summary['overall_mean_carbon_ppm']} ppm | "
        f"Wind-Carbon Corr: {summary['wind_carbon_correlation']}"
    )


if __name__ == "__main__":
    main()
'@ | Set-Content -Path src\eda_summary.py -Encoding UTF8