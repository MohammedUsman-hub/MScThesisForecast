"""
Route-level SARIMA and Holt-Winters-family forecast for average monthly seat capacity.

Usage:
    python CathayPacific_SARIMA_HoltWinters_Forecast.py "CathayPacificForecast.xlsx - Sheet1.csv"

Outputs:
    - CathayPacific_Forecast_to_Dec2026.csv
    - One PNG per directional route
    - CathayPacific_All_Routes_Forecast.png

Dependencies:
    numpy
    statsmodels
    matplotlib
"""

from __future__ import annotations

import argparse
import calendar
import csv
import os
import warnings
from collections import defaultdict
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


FORECAST_MONTHS = [datetime(2026, month, 1) for month in range(8, 13)]


def normalize_city(city: str) -> str:
    """Correct the July London label inconsistency in the supplied file."""
    city = city.strip()
    return city[:-3] if city.endswith(" 00") else city


def load_data(path: str) -> list[dict]:
    required = {
        "Airline",
        "Dep City",
        "Arr City",
        "Seat",
        "Date",
        "Average Monthly Capacity",
    }
    records: list[dict] = []

    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain these columns: {sorted(required)}")

        for row in reader:
            records.append(
                {
                    "Airline": row["Airline"].strip(),
                    "Dep City": normalize_city(row["Dep City"]),
                    "Arr City": normalize_city(row["Arr City"]),
                    "Seat": float(row["Seat"]),
                    "Date": datetime.strptime(row["Date"], "%Y-%m"),
                    "Average Monthly Capacity": float(
                        row["Average Monthly Capacity"]
                    ),
                }
            )
    if not records:
        raise ValueError("The CSV contains no data rows.")
    return records


def aggregate_route_month(records: list[dict]) -> list[dict]:
    """Aggregate duplicate directional route-month rows, if any."""
    grouped = defaultdict(lambda: {"airline": "", "seat": 0.0, "capacity": 0.0, "n": 0})

    for row in records:
        key = (row["Dep City"], row["Arr City"], row["Date"])
        grouped[key]["airline"] = row["Airline"]
        grouped[key]["seat"] += row["Seat"]
        grouped[key]["capacity"] += row["Average Monthly Capacity"]
        grouped[key]["n"] += 1

    output: list[dict] = []
    for (dep, arr, date), values in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])
    ):
        output.append(
            {
                "Airline": values["airline"],
                "Dep City": dep,
                "Arr City": arr,
                "Date": date,
                "Seat": values["seat"],
                "Average Monthly Capacity": values["capacity"] / values["n"],
            }
        )
    return output


SARIMA_SPECS = [
    {"order": (0, 1, 0), "trend": "n"},
    {"order": (0, 1, 0), "trend": "t"},
    {"order": (1, 0, 0), "trend": "c"},
    {"order": (0, 0, 1), "trend": "c"},
    {"order": (1, 1, 0), "trend": "n"},
    {"order": (0, 1, 1), "trend": "n"},
]

HOLT_SPECS = [
    {"name": "Simple exponential smoothing", "kind": "ses"},
    {"name": "Holt linear trend", "kind": "holt", "damped": False},
    {"name": "Holt damped trend", "kind": "holt", "damped": True},
]


def fit_sarima(values: np.ndarray, spec: dict):
    # Seasonal AR/MA terms are deliberately zero because only seven months
    # are available. A full 12-month seasonal cycle cannot be estimated.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(
            values,
            order=spec["order"],
            seasonal_order=(0, 0, 0, 12),
            trend=spec["trend"],
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=300)


def fit_holt(values: np.ndarray, spec: dict):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if spec["kind"] == "ses":
            return SimpleExpSmoothing(
                values, initialization_method="estimated"
            ).fit(optimized=True)
        return Holt(
            values,
            damped_trend=spec.get("damped", False),
            initialization_method="estimated",
        ).fit(optimized=True)


def mean_absolute_error(actual: list[float], predicted: list[float]) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rolling_validation_score(
    values: np.ndarray, fit_function, spec: dict, minimum_train: int = 4
) -> float:
    """One-step-ahead rolling validation on the final observations."""
    actual: list[float] = []
    predicted: list[float] = []

    for index in range(minimum_train, len(values)):
        try:
            model = fit_function(values[:index], spec)
            forecast = float(np.asarray(model.forecast(1))[0])
            if not np.isfinite(forecast):
                return float("inf")
            actual.append(float(values[index]))
            predicted.append(max(0.0, forecast))
        except Exception:
            return float("inf")

    return mean_absolute_error(actual, predicted) if actual else float("inf")


def forecast_route(values: np.ndarray) -> dict:
    sarima_rank = sorted(
        (
            (rolling_validation_score(values, fit_sarima, spec), spec)
            for spec in SARIMA_SPECS
        ),
        key=lambda item: item[0],
    )
    holt_rank = sorted(
        (
            (rolling_validation_score(values, fit_holt, spec), spec)
            for spec in HOLT_SPECS
        ),
        key=lambda item: item[0],
    )

    sarima_mae, sarima_spec = sarima_rank[0]
    holt_mae, holt_spec = holt_rank[0]

    sarima_model = fit_sarima(values, sarima_spec)
    holt_model = fit_holt(values, holt_spec)

    sarima_forecast = np.maximum(
        0.0, np.asarray(sarima_model.forecast(len(FORECAST_MONTHS)), dtype=float)
    )
    holt_forecast = np.maximum(
        0.0, np.asarray(holt_model.forecast(len(FORECAST_MONTHS)), dtype=float)
    )
    combined = (sarima_forecast + holt_forecast) / 2.0

    return {
        "sarima_spec": sarima_spec,
        "sarima_mae": sarima_mae,
        "holt_spec": holt_spec,
        "holt_mae": holt_mae,
        "sarima": sarima_forecast,
        "holt": holt_forecast,
        "combined": combined,
    }


def safe_filename(text: str) -> str:
    return (
        text.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "-")
        .replace("→", "to")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", help="Path to the input CSV file")
    parser.add_argument(
        "--output-dir",
        default="cathay_forecast_output",
        help="Directory for forecast files",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    cleaned = aggregate_route_month(load_data(args.csv_path))

    routes = sorted({(row["Dep City"], row["Arr City"]) for row in cleaned})
    series_by_route: dict[tuple[str, str], list[tuple[datetime, float]]] = {}

    for route in routes:
        series_by_route[route] = sorted(
            (
                (row["Date"], row["Average Monthly Capacity"])
                for row in cleaned
                if (row["Dep City"], row["Arr City"]) == route
            ),
            key=lambda item: item[0],
        )

    results: dict[tuple[str, str], dict] = {}
    output_rows: list[dict] = []

    for route, observations in series_by_route.items():
        values = np.asarray([value for _, value in observations], dtype=float)
        if len(values) < 5:
            raise ValueError(
                f"Route {route[0]} to {route[1]} has fewer than five observations."
            )

        result = forecast_route(values)
        results[route] = result

        for date, sarima_value, holt_value, combined_value in zip(
            FORECAST_MONTHS,
            result["sarima"],
            result["holt"],
            result["combined"],
        ):
            days = calendar.monthrange(date.year, date.month)[1]
            output_rows.append(
                {
                    "Airline": "Cathay Pacific Airways",
                    "Dep City": route[0],
                    "Arr City": route[1],
                    "Route": f"{route[0]} → {route[1]}",
                    "Date": date.strftime("%Y-%m"),
                    "SARIMA Forecast": round(float(sarima_value), 2),
                    "Holt-Winters Forecast": round(float(holt_value), 2),
                    "Combined Forecast": round(float(combined_value), 2),
                    "Forecast Range Low": round(
                        float(min(sarima_value, holt_value)), 2
                    ),
                    "Forecast Range High": round(
                        float(max(sarima_value, holt_value)), 2
                    ),
                    "Implied Monthly Seats": round(float(combined_value * days), 2),
                }
            )

        historical_dates = [date for date, _ in observations]
        historical_values = [value for _, value in observations]

        figure, axis = plt.subplots(figsize=(10, 5.5))
        axis.plot(historical_dates, historical_values, marker="o", label="Actual")
        axis.plot(
            FORECAST_MONTHS,
            result["sarima"],
            marker="o",
            linestyle="--",
            label="SARIMA",
        )
        axis.plot(
            FORECAST_MONTHS,
            result["holt"],
            marker="o",
            linestyle="--",
            label="Holt-Winters",
        )
        axis.plot(
            FORECAST_MONTHS,
            result["combined"],
            marker="o",
            linewidth=2.5,
            label="Combined forecast",
        )
        axis.axvline(datetime(2026, 7, 15), linestyle=":", linewidth=1)
        axis.set_title(
            f"Average monthly seat capacity: {route[0]} to {route[1]}"
        )
        axis.set_xlabel("Month")
        axis.set_ylabel("Average capacity (source measure)")
        axis.grid(True, alpha=0.25)
        axis.legend()
        figure.autofmt_xdate()
        figure.tight_layout()
        figure.savefig(
            os.path.join(
                args.output_dir,
                safe_filename(f"{route[0]}_to_{route[1]}") + ".png",
            ),
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(figure)

    csv_output = os.path.join(
        args.output_dir, "CathayPacific_Forecast_to_Dec2026.csv"
    )
    fieldnames = [
        "Airline",
        "Dep City",
        "Arr City",
        "Route",
        "Date",
        "SARIMA Forecast",
        "Holt-Winters Forecast",
        "Combined Forecast",
        "Forecast Range Low",
        "Forecast Range High",
        "Implied Monthly Seats",
    ]
    with open(csv_output, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    figure, axis = plt.subplots(figsize=(11, 6))
    for route, observations in series_by_route.items():
        dates = [date for date, _ in observations] + FORECAST_MONTHS
        values = [value for _, value in observations] + list(
            results[route]["combined"]
        )
        axis.plot(dates, values, marker="o", label=f"{route[0]} → {route[1]}")

    axis.axvline(datetime(2026, 7, 15), linestyle=":", linewidth=1)
    axis.set_title("Cathay Pacific route capacity: actuals and combined forecast")
    axis.set_xlabel("Month")
    axis.set_ylabel("Average capacity (source measure)")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(
        os.path.join(args.output_dir, "CathayPacific_All_Routes_Forecast.png"),
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    print(f"Forecast CSV: {csv_output}")
    print(f"Graphs directory: {args.output_dir}")


if __name__ == "__main__":
    main()
