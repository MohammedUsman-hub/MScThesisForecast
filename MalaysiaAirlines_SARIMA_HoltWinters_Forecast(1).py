
"""
Malaysia Airlines route-level SARIMA and Holt-Winters-family forecast.

The source file contains January-July 2026 data. Because fewer than 12 months
are available, the SARIMA implementation uses non-seasonal ARIMA candidates
through statsmodels SARIMAX, and the Holt-Winters family uses SES/Holt trend
candidates without a seasonal component.

Outputs:
- MalaysiaAirlines_Forecast_to_Dec2026.csv
- MalaysiaAirlines_SARIMA_HoltWinters_Forecast.xlsx
- MalaysiaAirlines_All_Routes_Forecast.png
- one PNG per directional route
- MalaysiaAirlines_Forecast_Graphs.zip
"""

from __future__ import annotations

import calendar
import csv
import math
import warnings
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from artifact_tool import Workbook, SpreadsheetFile


INPUT_PATH = Path("/mnt/data/MalaysiaAirlinesForecast.xlsx - Sheet1.csv")
OUTPUT_DIR = Path("/mnt/data")
FORECAST_MONTHS = [datetime(2026, month, 1) for month in range(8, 13)]

OUTPUT_CSV = OUTPUT_DIR / "MalaysiaAirlines_Forecast_to_Dec2026.csv"
OUTPUT_XLSX = OUTPUT_DIR / "MalaysiaAirlines_SARIMA_HoltWinters_Forecast.xlsx"
OUTPUT_ALL_GRAPH = OUTPUT_DIR / "MalaysiaAirlines_All_Routes_Forecast.png"
OUTPUT_ZIP = OUTPUT_DIR / "MalaysiaAirlines_Forecast_Graphs.zip"
OUTPUT_PREVIEW = OUTPUT_DIR / "MalaysiaAirlines_Workbook_Preview.png"


def normalize_city(city: str) -> str:
    city = city.strip()
    if city.endswith(" 00"):
        return city[:-3]
    return city


def load_data(path: Path) -> list[dict]:
    required = {
        "Airline",
        "Dep City",
        "Arr City",
        "Seat",
        "Date",
        "Average Daily Capacity",
    }
    records: list[dict] = []

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain these columns: {sorted(required)}")

        for row_number, row in enumerate(reader, start=2):
            try:
                records.append(
                    {
                        "Source Row": row_number,
                        "Airline": row["Airline"].strip(),
                        "Original Dep City": row["Dep City"].strip(),
                        "Original Arr City": row["Arr City"].strip(),
                        "Dep City": normalize_city(row["Dep City"]),
                        "Arr City": normalize_city(row["Arr City"]),
                        "Seat": float(row["Seat"]),
                        "Date": datetime.strptime(row["Date"], "%Y-%m"),
                        "Average Daily Capacity": float(row["Average Daily Capacity"]),
                    }
                )
            except Exception as exc:
                raise ValueError(f"Invalid data at CSV row {row_number}: {exc}") from exc

    if not records:
        raise ValueError("The CSV contains no data rows.")
    return records


def clean_route_month(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Standardise the London label and resolve overlapping route-month records.

    When multiple records become the same directional route and month after
    normalisation, retain the record with the largest Seat value. This avoids
    double-counting an overlapping lower-capacity row while preserving the
    more complete observation.
    """
    grouped: dict[tuple[str, str, datetime], list[dict]] = defaultdict(list)
    for row in records:
        grouped[(row["Dep City"], row["Arr City"], row["Date"])].append(row)

    cleaned: list[dict] = []
    cleaning_log: list[dict] = []

    for (dep, arr, date), candidates in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])
    ):
        selected = max(
            candidates,
            key=lambda row: (row["Seat"], row["Average Daily Capacity"], -row["Source Row"]),
        )
        cleaned.append(
            {
                "Airline": selected["Airline"],
                "Dep City": dep,
                "Arr City": arr,
                "Date": date,
                "Seat": selected["Seat"],
                "Average Daily Capacity": selected["Average Daily Capacity"],
                "Source Row": selected["Source Row"],
            }
        )

        if len(candidates) > 1:
            discarded = [row for row in candidates if row is not selected]
            cleaning_log.append(
                {
                    "Date": date,
                    "Route": f"{dep} → {arr}",
                    "Action": "Overlapping route-month resolved",
                    "Details": (
                        f"Retained source row {selected['Source Row']} "
                        f"(Seat={selected['Seat']:.0f}, capacity={selected['Average Daily Capacity']:.2f}); "
                        + "; ".join(
                            f"excluded row {row['Source Row']} "
                            f"(Seat={row['Seat']:.0f}, capacity={row['Average Daily Capacity']:.2f})"
                            for row in discarded
                        )
                    ),
                }
            )

    changed_rows = [
        row
        for row in records
        if row["Original Dep City"] != row["Dep City"]
        or row["Original Arr City"] != row["Arr City"]
    ]
    if changed_rows:
        cleaning_log.insert(
            0,
            {
                "Date": None,
                "Route": "All affected London routes",
                "Action": "City label standardised",
                "Details": (
                    f"Changed 'London (GB) 00' to 'London (GB)' in "
                    f"{len(changed_rows)} source rows."
                ),
            },
        )

    return cleaned, cleaning_log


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
    replacements = {
        " ": "_",
        "(": "",
        ")": "",
        "/": "-",
        "→": "to",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def build_forecasts(cleaned: list[dict]):
    routes = sorted({(row["Dep City"], row["Arr City"]) for row in cleaned})
    series_by_route: dict[tuple[str, str], list[tuple[datetime, float]]] = {}

    for route in routes:
        observations = sorted(
            (
                (row["Date"], row["Average Daily Capacity"])
                for row in cleaned
                if (row["Dep City"], row["Arr City"]) == route
            ),
            key=lambda item: item[0],
        )
        if len(observations) < 5:
            raise ValueError(
                f"Route {route[0]} to {route[1]} has fewer than five observations."
            )
        series_by_route[route] = observations

    results: dict[tuple[str, str], dict] = {}
    output_rows: list[dict] = []
    model_rows: list[dict] = []

    for route, observations in series_by_route.items():
        values = np.asarray([value for _, value in observations], dtype=float)
        result = forecast_route(values)
        results[route] = result

        sarima_label = (
            f"SARIMAX order={result['sarima_spec']['order']}, "
            f"trend={result['sarima_spec']['trend']}"
        )
        holt_label = result["holt_spec"]["name"]

        model_rows.append(
            {
                "Route": f"{route[0]} → {route[1]}",
                "Observations": len(values),
                "Selected SARIMA": sarima_label,
                "SARIMA Validation MAE": result["sarima_mae"],
                "Selected Holt-Winters Family": holt_label,
                "Holt Validation MAE": result["holt_mae"],
            }
        )

        for date, sarima_value, holt_value, combined_value in zip(
            FORECAST_MONTHS,
            result["sarima"],
            result["holt"],
            result["combined"],
        ):
            output_rows.append(
                {
                    "Airline": "Malaysia Airlines",
                    "Dep City": route[0],
                    "Arr City": route[1],
                    "Route": f"{route[0]} → {route[1]}",
                    "Date": date,
                    "SARIMA Forecast": round(float(sarima_value), 4),
                    "Holt-Winters Forecast": round(float(holt_value), 4),
                    "Combined Forecast": round(float(combined_value), 4),
                    "Days in Month": calendar.monthrange(date.year, date.month)[1],
                    "Forecast Range Low": round(
                        float(min(sarima_value, holt_value)), 4
                    ),
                    "Forecast Range High": round(
                        float(max(sarima_value, holt_value)), 4
                    ),
                }
            )

    return series_by_route, results, output_rows, model_rows


def create_graphs(series_by_route, results):
    route_graphs: list[Path] = []

    for route, observations in series_by_route.items():
        historical_dates = [date for date, _ in observations]
        historical_values = [value for _, value in observations]

        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(historical_dates, historical_values, marker="o", label="Actual")
        ax.plot(
            FORECAST_MONTHS,
            results[route]["sarima"],
            marker="o",
            linestyle="--",
            label="SARIMA",
        )
        ax.plot(
            FORECAST_MONTHS,
            results[route]["holt"],
            marker="o",
            linestyle="--",
            label="Holt-Winters family",
        )
        ax.plot(
            FORECAST_MONTHS,
            results[route]["combined"],
            marker="o",
            linewidth=2.5,
            label="Combined forecast",
        )
        ax.axvline(datetime(2026, 7, 15), linestyle=":", linewidth=1)
        ax.set_title(f"Malaysia Airlines capacity: {route[0]} to {route[1]}")
        ax.set_xlabel("Month")
        ax.set_ylabel("Average daily seat capacity")
        ax.grid(True, alpha=0.25)
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        fig.autofmt_xdate()
        fig.tight_layout()

        graph_path = OUTPUT_DIR / (
            "MalaysiaAirlines_" + safe_filename(f"{route[0]}_to_{route[1]}") + ".png"
        )
        fig.savefig(graph_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        route_graphs.append(graph_path)

    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    for route, observations in series_by_route.items():
        dates = [date for date, _ in observations] + FORECAST_MONTHS
        values = [value for _, value in observations] + list(
            results[route]["combined"]
        )
        ax.plot(dates, values, marker="o", label=f"{route[0]} → {route[1]}")

    ax.axvline(datetime(2026, 7, 15), linestyle=":", linewidth=1)
    ax.set_title("Malaysia Airlines route capacity: actuals and combined forecast")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average daily seat capacity")
    ax.grid(True, alpha=0.25)
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT_ALL_GRAPH, dpi=180, bbox_inches="tight")
    plt.close(fig)

    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(OUTPUT_ALL_GRAPH, OUTPUT_ALL_GRAPH.name)
        for graph_path in route_graphs:
            archive.write(graph_path, graph_path.name)

    return route_graphs


def write_forecast_csv(output_rows: list[dict]):
    fieldnames = [
        "Airline",
        "Dep City",
        "Arr City",
        "Route",
        "Date",
        "SARIMA Forecast",
        "Holt-Winters Forecast",
        "Combined Forecast",
        "Days in Month",
        "Implied Monthly Seats",
        "Forecast Range Low",
        "Forecast Range High",
    ]

    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in output_rows:
            csv_row = dict(row)
            csv_row["Date"] = row["Date"].strftime("%Y-%m")
            csv_row["SARIMA Forecast"] = round(row["SARIMA Forecast"], 2)
            csv_row["Holt-Winters Forecast"] = round(
                row["Holt-Winters Forecast"], 2
            )
            csv_row["Combined Forecast"] = round(row["Combined Forecast"], 2)
            csv_row["Implied Monthly Seats"] = round(
                row["Combined Forecast"] * row["Days in Month"], 2
            )
            csv_row["Forecast Range Low"] = round(row["Forecast Range Low"], 2)
            csv_row["Forecast Range High"] = round(row["Forecast Range High"], 2)
            writer.writerow(csv_row)


def build_workbook(
    cleaned: list[dict],
    cleaning_log: list[dict],
    output_rows: list[dict],
    model_rows: list[dict],
    series_by_route,
    results,
):
    wb = Workbook.create()

    summary = wb.worksheets.add("Forecast Summary")
    historical = wb.worksheets.add("Historical Data")
    detail = wb.worksheets.add("Forecast Detail")
    models = wb.worksheets.add("Model Evaluation")
    notes = wb.worksheets.add("Cleaning Notes")
    chart_data = wb.worksheets.add("Chart Data")

    title_format = {
        "fill": "#17365D",
        "font": {"bold": True, "color": "#FFFFFF", "size": 16},
        "horizontal_alignment": "left",
        "vertical_alignment": "center",
    }
    section_format = {
        "fill": "#D9EAF7",
        "font": {"bold": True, "color": "#17365D"},
        "horizontal_alignment": "left",
        "vertical_alignment": "center",
    }
    header_format = {
        "fill": "#4472C4",
        "font": {"bold": True, "color": "#FFFFFF"},
        "horizontal_alignment": "center",
        "vertical_alignment": "center",
        "wrap_text": True,
        "borders": {
            "top": {"style": "thin", "color": "#D9E1F2"},
            "bottom": {"style": "thin", "color": "#D9E1F2"},
            "left": {"style": "thin", "color": "#D9E1F2"},
            "right": {"style": "thin", "color": "#D9E1F2"},
        },
    }
    subheader_format = {
        "fill": "#EAF2F8",
        "font": {"bold": True, "color": "#1F1F1F"},
        "horizontal_alignment": "center",
        "vertical_alignment": "center",
        "wrap_text": True,
    }

    # Forecast Summary
    summary.merge_cells("A1:H2")
    summary.get_range("A1").values = [[
        "Malaysia Airlines SARIMA and Holt-Winters Forecast to December 2026"
    ]]
    summary.get_range("A1:H2").format = title_format
    summary.get_range("A1:H2").format.row_height = 26

    summary.get_range("A4:H4").merge()
    summary.get_range("A4").values = [[
        "Methodology and interpretation"
    ]]
    summary.get_range("A4:H4").format = section_format

    summary.get_range("A5:H7").merge()
    summary.get_range("A5").values = [[
        "The source contains seven monthly observations (January-July 2026). "
        "A full 12-month seasonal cycle cannot be estimated reliably, so the "
        "SARIMAX implementation tests conservative non-seasonal ARIMA structures, "
        "while the Holt-Winters family tests simple exponential smoothing and "
        "Holt trend variants. Each family is selected using rolling one-step "
        "validation, and the final forecast is the mean of the two selected models. "
        "The source measure is Average Daily Capacity; implied monthly seats are "
        "calculated separately using the actual number of days in each forecast month."
    ]]
    summary.get_range("A5:H7").format.wrap_text = True
    summary.get_range("A5:H7").format.vertical_alignment = "top"
    summary.get_range("A5:H7").format.row_height = 27

    routes = sorted(series_by_route.keys())
    months = FORECAST_MONTHS

    summary.get_range("A9:F9").merge()
    summary.get_range("A9").values = [["Combined average daily capacity forecast"]]
    summary.get_range("A9:F9").format = section_format

    forecast_matrix = [["Route"] + months]
    for route in routes:
        row = [f"{route[0]} → {route[1]}"]
        row.extend(round(float(v), 2) for v in results[route]["combined"])
        forecast_matrix.append(row)

    summary.get_range_by_indexes(9, 0, len(forecast_matrix), 6).values = forecast_matrix
    summary.get_range("A10:F10").format = header_format
    summary.get_range("B10:F10").format.number_format = "mmm yyyy"
    summary.get_range(f"B11:F{10 + len(routes)}").format.number_format = "0.00"
    summary.get_range(f"A11:A{10 + len(routes)}").format.wrap_text = True
    summary.get_range(f"B11:F{10 + len(routes)}").conditional_formats.add_data_bar(
        {"color": "accent5", "gradient": True}
    )

    seats_start = 16
    summary.get_range(f"A{seats_start}:F{seats_start}").merge()
    summary.get_range(f"A{seats_start}").values = [[
        "Implied monthly seat forecast"
    ]]
    summary.get_range(f"A{seats_start}:F{seats_start}").format = section_format

    seats_matrix = [["Route"] + months]
    for route in routes:
        row = [f"{route[0]} → {route[1]}"]
        row.extend(
            round(
                float(value)
                * calendar.monthrange(date.year, date.month)[1],
                0,
            )
            for value, date in zip(results[route]["combined"], months)
        )
        seats_matrix.append(row)

    summary.get_range_by_indexes(
        seats_start, 0, len(seats_matrix), 6
    ).values = seats_matrix
    summary.get_range(
        f"A{seats_start + 1}:F{seats_start + 1}"
    ).format = header_format
    summary.get_range(
        f"B{seats_start + 1}:F{seats_start + 1}"
    ).format.number_format = "mmm yyyy"
    summary.get_range(
        f"B{seats_start + 2}:F{seats_start + 1 + len(routes)}"
    ).format.number_format = "#,##0"

    summary.get_range("A23:H23").merge()
    summary.get_range("A23").values = [["Important limitation"]]
    summary.get_range("A23:H23").format = section_format
    summary.get_range("A24:H25").merge()
    summary.get_range("A24").values = [[
        "These are short-horizon statistical estimates based on only seven months "
        "of supplied data. They should be interpreted as indicative rather than "
        "a definitive airline schedule. Opposite-direction route lines may overlap "
        "because the source values are identical after cleaning."
    ]]
    summary.get_range("A24:H25").format.wrap_text = True
    summary.get_range("A24:H25").format.row_height = 26

    summary.freeze_panes.freeze_rows(2)
    summary.get_range("A1:A25").format.column_width = 30
    summary.get_range("B1:F25").format.column_width = 15
    summary.get_range("G1:H25").format.column_width = 14

    # Historical Data
    historical_headers = [
        "Airline",
        "Dep City",
        "Arr City",
        "Route",
        "Date",
        "Monthly Seat Record",
        "Average Daily Capacity",
        "Source Row Retained",
    ]
    historical_rows = []
    for row in sorted(cleaned, key=lambda x: (x["Date"], x["Dep City"], x["Arr City"])):
        historical_rows.append(
            [
                row["Airline"],
                row["Dep City"],
                row["Arr City"],
                f"{row['Dep City']} → {row['Arr City']}",
                row["Date"],
                row["Seat"],
                row["Average Daily Capacity"],
                row["Source Row"],
            ]
        )
    historical.get_range("A1:H1").values = [historical_headers]
    historical.get_range("A1:H1").format = header_format
    historical.get_range_by_indexes(1, 0, len(historical_rows), 8).values = historical_rows
    historical.get_range(f"E2:E{len(historical_rows)+1}").format.number_format = "mmm yyyy"
    historical.get_range(f"F2:F{len(historical_rows)+1}").format.number_format = "#,##0"
    historical.get_range(f"G2:G{len(historical_rows)+1}").format.number_format = "0.00"
    historical.tables.add(
        f"A1:H{len(historical_rows)+1}", True, "HistoricalDataTable"
    )
    historical.freeze_panes.freeze_rows(1)
    historical.get_range("A:H").format.autofit_columns()
    historical.get_range("A:A").format.column_width = 26
    historical.get_range("D:D").format.column_width = 34

    # Forecast Detail
    detail_headers = [
        "Airline",
        "Dep City",
        "Arr City",
        "Route",
        "Date",
        "SARIMA Forecast",
        "Holt-Winters Forecast",
        "Combined Forecast",
        "Days in Month",
        "Implied Monthly Seats",
        "Forecast Range Low",
        "Forecast Range High",
    ]
    detail_values = []
    for row in output_rows:
        detail_values.append(
            [
                row["Airline"],
                row["Dep City"],
                row["Arr City"],
                row["Route"],
                row["Date"],
                row["SARIMA Forecast"],
                row["Holt-Winters Forecast"],
                row["Combined Forecast"],
                row["Days in Month"],
                None,
                row["Forecast Range Low"],
                row["Forecast Range High"],
            ]
        )
    detail.get_range("A1:L1").values = [detail_headers]
    detail.get_range("A1:L1").format = header_format
    detail.get_range_by_indexes(1, 0, len(detail_values), 12).values = detail_values
    detail.get_range("J2").formulas = [["=H2*I2"]]
    detail.get_range(f"J2:J{len(detail_values)+1}").fill_down()
    detail.get_range(f"E2:E{len(detail_values)+1}").format.number_format = "mmm yyyy"
    detail.get_range(f"F2:H{len(detail_values)+1}").format.number_format = "0.00"
    detail.get_range(f"J2:J{len(detail_values)+1}").format.number_format = "#,##0.00"
    detail.get_range(f"K2:L{len(detail_values)+1}").format.number_format = "0.00"
    detail.get_range(f"H2:H{len(detail_values)+1}").conditional_formats.add_data_bar(
        {"color": "accent5", "gradient": True}
    )
    detail.tables.add(
        f"A1:L{len(detail_values)+1}", True, "ForecastDetailTable"
    )
    detail.freeze_panes.freeze_rows(1)
    detail.get_range("A:L").format.autofit_columns()
    detail.get_range("A:A").format.column_width = 26
    detail.get_range("D:D").format.column_width = 34

    # Model Evaluation
    model_headers = [
        "Route",
        "Observations",
        "Selected SARIMA",
        "SARIMA Validation MAE",
        "Selected Holt-Winters Family",
        "Holt Validation MAE",
        "Interpretation",
    ]
    model_values = []
    for row in model_rows:
        model_values.append(
            [
                row["Route"],
                row["Observations"],
                row["Selected SARIMA"],
                row["SARIMA Validation MAE"],
                row["Selected Holt-Winters Family"],
                row["Holt Validation MAE"],
                "Lower MAE indicates better one-step validation performance within the candidate family.",
            ]
        )
    models.get_range("A1:G1").values = [model_headers]
    models.get_range("A1:G1").format = header_format
    models.get_range_by_indexes(1, 0, len(model_values), 7).values = model_values
    models.get_range(f"D2:D{len(model_values)+1}").format.number_format = "0.000"
    models.get_range(f"F2:F{len(model_values)+1}").format.number_format = "0.000"
    models.get_range(f"A2:G{len(model_values)+1}").format.wrap_text = True
    models.tables.add(
        f"A1:G{len(model_values)+1}", True, "ModelEvaluationTable"
    )
    models.freeze_panes.freeze_rows(1)
    models.get_range("A:G").format.autofit_columns()
    models.get_range("A:A").format.column_width = 34
    models.get_range("C:C").format.column_width = 31
    models.get_range("E:E").format.column_width = 28
    models.get_range("G:G").format.column_width = 42

    # Cleaning Notes
    notes.merge_cells("A1:D2")
    notes.get_range("A1").values = [["Data cleaning decisions"]]
    notes.get_range("A1:D2").format = title_format

    note_headers = ["Date", "Route", "Action", "Details"]
    note_values = []
    for row in cleaning_log:
        note_values.append(
            [
                row["Date"],
                row["Route"],
                row["Action"],
                row["Details"],
            ]
        )
    if not note_values:
        note_values = [[None, "All routes", "No changes", "No cleaning changes were required."]]

    notes.get_range("A4:D4").values = [note_headers]
    notes.get_range("A4:D4").format = header_format
    notes.get_range_by_indexes(4, 0, len(note_values), 4).values = note_values
    notes.get_range(f"A5:A{len(note_values)+4}").format.number_format = "mmm yyyy"
    notes.get_range(f"A5:D{len(note_values)+4}").format.wrap_text = True
    notes.get_range("A:D").format.autofit_columns()
    notes.get_range("B:B").format.column_width = 32
    notes.get_range("C:C").format.column_width = 31
    notes.get_range("D:D").format.column_width = 75
    notes.freeze_panes.freeze_rows(4)

    # Chart Data, Jan-Dec actual + combined forecast
    all_months = [datetime(2026, month, 1) for month in range(1, 13)]
    chart_headers = ["Month"] + [f"{r[0]} → {r[1]}" for r in routes]
    chart_rows = []
    cleaned_lookup = {
        (row["Dep City"], row["Arr City"], row["Date"]): row["Average Daily Capacity"]
        for row in cleaned
    }
    forecast_lookup = {
        (row["Dep City"], row["Arr City"], row["Date"]): row["Combined Forecast"]
        for row in output_rows
    }
    for month in all_months:
        values = [month.strftime("%b %Y")]
        for route in routes:
            values.append(
                cleaned_lookup.get(
                    (route[0], route[1], month),
                    forecast_lookup.get((route[0], route[1], month)),
                )
            )
        chart_rows.append(values)

    chart_data.get_range_by_indexes(0, 0, 1, len(chart_headers)).values = [chart_headers]
    chart_data.get_range("A1:E1").format = header_format
    chart_data.get_range_by_indexes(1, 0, len(chart_rows), len(chart_headers)).values = chart_rows
    chart_data.get_range(f"B2:E{len(chart_rows)+1}").format.number_format = "0.00"
    chart_data.freeze_panes.freeze_rows(1)
    chart_data.get_range("A:E").format.autofit_columns()
    chart_data.get_range("B:E").format.column_width = 32

    chart = summary.charts.add(
        "line", chart_data.get_range(f"A1:E{len(chart_rows)+1}")
    )
    chart.title_text = "Actual capacity and combined forecast by route"
    chart.has_legend = True
    chart.legend.position = "bottom"
    chart.set_position("H9", "Q25")
    try:
        chart.x_axis.number_format_code = "mmm yyyy"
        chart.x_axis.text_style.rotation = -45
    except Exception:
        pass

    # Export and verify
    SpreadsheetFile.export_xlsx(wb).save(str(OUTPUT_XLSX))

    preview = wb.render(
        {
            "sheet_name": "Forecast Summary",
            "range": "A1:Q25",
            "scale": 1.2,
        }
    )
    preview.save(str(OUTPUT_PREVIEW))

    key_check = wb.inspect(
        {
            "kind": "table",
            "range": "Forecast Summary!A9:F21",
            "include": "values,formulas",
            "table_max_rows": 20,
            "table_max_cols": 8,
        }
    )
    error_check = wb.inspect(
        {
            "kind": "match",
            "search_term": "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
            "options": {"use_regex": True, "max_results": 100},
            "summary": "final formula error scan",
        }
    )
    return key_check.ndjson, error_check.ndjson


def main():
    raw_records = load_data(INPUT_PATH)
    cleaned, cleaning_log = clean_route_month(raw_records)
    series_by_route, results, output_rows, model_rows = build_forecasts(cleaned)

    write_forecast_csv(output_rows)
    route_graphs = create_graphs(series_by_route, results)
    key_check, error_check = build_workbook(
        cleaned,
        cleaning_log,
        output_rows,
        model_rows,
        series_by_route,
        results,
    )

    print("Created:")
    for path in [
        OUTPUT_XLSX,
        OUTPUT_CSV,
        OUTPUT_ZIP,
        OUTPUT_ALL_GRAPH,
        OUTPUT_PREVIEW,
    ]:
        print(f"  {path}")
    print(f"  {len(route_graphs)} route-level graphs")
    print("\nWorkbook verification:")
    print(key_check)
    print(error_check)


if __name__ == "__main__":
    main()
