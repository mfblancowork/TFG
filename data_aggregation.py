from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from agent_torch.core.helpers import read_config


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_FOLDER = (
    PROJECT_ROOT
    / "synthetic"
    / "experiment_set_2"
    / "data"
)
INPUT_FOLDER = DATASET_FOLDER / "simulated_results"
OUTPUT_FOLDER = DATASET_FOLDER / "aggregation_results"


def aggregate_csv(data: pd.DataFrame) -> pd.Series:
    """Count raw trip rows or sum pre-aggregated travel weights."""
    route_columns = ["Origin", "End"]
    missing_columns = set(route_columns) - set(data.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing route columns: {sorted(missing_columns)}")

    grouped = data.groupby(route_columns)
    if "num_travels" not in data.columns:
        return grouped.size().rename("num_travels")

    weights = pd.to_numeric(data["num_travels"], errors="raise")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Travel weights must be finite and non-negative")
    return (
        data.assign(num_travels=weights)
        .groupby(route_columns)["num_travels"]
        .sum()
    )


def aggregate_aggregations(
    per_file: pd.DataFrame,
    station_ids: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return complete per-file proportions and their unweighted mean."""
    route_columns = ["Origin", "End"]
    files = per_file["file"].drop_duplicates().tolist()
    if not files or not station_ids:
        raise ValueError("Files and stations must both be non-empty")
    unknown_stations = set(per_file["Origin"].unique()) | set(per_file["End"].unique())
    unknown_stations -= set(station_ids)
    if unknown_stations:
        raise ValueError(
            f"Input routes are outside the configured grid: "
            f"stations={sorted(unknown_stations)}"
        )

    full_index = pd.MultiIndex.from_product(
        [files, station_ids, station_ids],
        names=["file", *route_columns],
    )
    complete = (
        per_file.set_index(["file", *route_columns])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    file_totals = complete.groupby("file")["num_travels"].transform("sum")
    if (file_totals <= 0).any():
        raise ValueError("Every input file must contain at least one travel")
    complete["num_travels"] /= file_totals
    overall = complete.groupby(route_columns, as_index=False)["num_travels"].mean()
    return complete, overall


def aggregate_folder(
    input_folder: Path,
    station_ids: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    csv_files = sorted(input_folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_folder}")

    summaries = []
    for csv_file in csv_files:
        summary = aggregate_csv(pd.read_csv(csv_file)).reset_index()
        if summary.empty:
            raise ValueError(f"No travels found in {csv_file}")
        summary.insert(0, "file", csv_file.stem)
        summaries.append(summary)

    per_file = pd.concat(summaries, ignore_index=True)
    if station_ids is None:
        max_station = int(max(per_file["Origin"].max(), per_file["End"].max()))
        station_ids = list(range(max_station + 1))
    return aggregate_aggregations(per_file, station_ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--input-folder", type=Path)
    args = parser.parse_args()

    config_path = args.config.resolve()
    try:
        relative = config_path.relative_to(PROJECT_ROOT)
        if (
            len(relative.parts) >= 2
            and relative.parts[0] in {"synthetic", "real_case"}
            and relative.parts[1].startswith("experiment_set_")
        ):
            dataset_folder = (
                PROJECT_ROOT
                / relative.parts[0]
                / relative.parts[1]
                / "data"
            )
        else:
            dataset_folder = DATASET_FOLDER
    except ValueError:
        dataset_folder = DATASET_FOLDER

    input_folder = args.input_folder or dataset_folder / "simulated_results"
    output_folder = dataset_folder / "aggregation_results"

    config = read_config(str(config_path))
    station_ids = list(range(config["simulation_metadata"]["num_stations"]))
    per_file, overall = aggregate_folder(
        input_folder,
        station_ids=station_ids,
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    per_file.to_csv(output_folder / "per_file_aggregations.csv", index=False)
    overall.to_csv(output_folder / "overall_aggregation.csv", index=False)


if __name__ == "__main__":
    main()

