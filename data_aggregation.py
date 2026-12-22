from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from agent_torch.core.helpers import read_config


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_FOLDER = (
    PROJECT_ROOT
    / "synthetic"
    / "experiment_set_3"
    / "data"
)
INPUT_FOLDER = DATASET_FOLDER / "simulated_results"
OUTPUT_FOLDER = DATASET_FOLDER / "aggregation_results"


def typed_trajectory_files(input_folder: Path) -> list[Path]:
    csv_files = sorted(input_folder.glob("*.csv"))
    suffixed_files = [
        path for path in csv_files if path.stem.endswith("_by_type")
    ]
    if suffixed_files:
        return suffixed_files
    return [
        path
        for path in csv_files
        if "Type" in pd.read_csv(path, nrows=0).columns
    ]


def aggregate_csv(
    data: pd.DataFrame,
    by_travel_type: bool = False,
) -> pd.Series:
    """Count raw trip rows or sum pre-aggregated travel weights."""
    route_columns = ["Origin", "End"]
    group_columns = ["Type", *route_columns] if by_travel_type else route_columns
    if by_travel_type and "Type" not in data.columns:
        raise ValueError("CSV is missing the Type column")
    missing_columns = set(route_columns) - set(data.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing route columns: {sorted(missing_columns)}")

    grouped = data.groupby(group_columns)
    if "num_travels" not in data.columns:
        return grouped.size().rename("num_travels")

    weights = pd.to_numeric(data["num_travels"], errors="raise")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Travel weights must be finite and non-negative")
    return (
        data.assign(num_travels=weights)
        .groupby(group_columns)["num_travels"]
        .sum()
    )


def aggregate_aggregations(
    per_file: pd.DataFrame,
    station_ids: list[int],
    type_ids: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return complete per-file proportions and their unweighted mean."""
    route_columns = ["Origin", "End"]
    has_types = "Type" in per_file.columns
    if has_types and not type_ids:
        type_ids = sorted(per_file["Type"].unique().tolist())
    group_columns = ["Type", *route_columns] if has_types else route_columns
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

    index_values = [files]
    index_names = ["file"]
    if has_types:
        unknown_types = set(per_file["Type"].unique()) - set(type_ids)
        if unknown_types:
            raise ValueError(
                f"Input travels contain unknown types: {sorted(unknown_types)}"
            )
        index_values.append(type_ids)
        index_names.append("Type")
    index_values.extend([station_ids, station_ids])
    index_names.extend(route_columns)
    full_index = pd.MultiIndex.from_product(index_values, names=index_names)
    complete = (
        per_file.set_index(["file", *group_columns])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    file_totals = complete.groupby("file")["num_travels"].transform("sum")
    if (file_totals <= 0).any():
        raise ValueError("Every input file must contain at least one travel")
    complete["num_travels"] /= file_totals
    overall = complete.groupby(group_columns, as_index=False)["num_travels"].mean()
    return complete, overall


def aggregate_folder(
    input_folder: Path,
    station_ids: list[int] | None = None,
    type_ids: list[int] | None = None,
    by_travel_type: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    csv_files = sorted(input_folder.glob("*.csv"))
    if by_travel_type:
        csv_files = typed_trajectory_files(input_folder)
    else:
        route_files = [
            path for path in csv_files if not path.stem.endswith("_by_type")
        ]
        csv_files = route_files or csv_files
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_folder}")

    summaries = []
    for csv_file in csv_files:
        summary = aggregate_csv(
            pd.read_csv(csv_file),
            by_travel_type=by_travel_type,
        ).reset_index()
        if summary.empty:
            raise ValueError(f"No travels found in {csv_file}")
        summary.insert(0, "file", csv_file.stem)
        summaries.append(summary)

    per_file = pd.concat(summaries, ignore_index=True)
    if station_ids is None:
        max_station = int(max(per_file["Origin"].max(), per_file["End"].max()))
        station_ids = list(range(max_station + 1))
    return aggregate_aggregations(per_file, station_ids, type_ids=type_ids)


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
    type_ids = config["state"]["environment"]["type_travel"]["value"]
    per_file, overall = aggregate_folder(
        input_folder,
        station_ids=station_ids,
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    per_file.to_csv(output_folder / "per_file_aggregations.csv", index=False)
    overall.to_csv(output_folder / "overall_aggregation.csv", index=False)
    if typed_trajectory_files(input_folder):
        typed_per_file, typed_overall = aggregate_folder(
            input_folder,
            station_ids=station_ids,
            type_ids=type_ids,
            by_travel_type=True,
        )
        typed_per_file.to_csv(
            output_folder / "per_file_aggregations_by_type.csv",
            index=False,
        )
        typed_overall.to_csv(
            output_folder / "overall_aggregation_by_type.csv",
            index=False,
        )


if __name__ == "__main__":
    main()

