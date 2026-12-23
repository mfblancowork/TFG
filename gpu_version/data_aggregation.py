from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import torch
from agent_torch.core.helpers import read_config

from device import require_cuda


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GPU_VERSION_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = GPU_VERSION_ROOT / "config.yaml"
DEFAULT_DATASET = PROJECT_ROOT / "gpu_version" / "data"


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


def _integer_labels(
    values: pd.Series,
    labels: list[int],
    column_name: str,
    device: torch.device,
) -> torch.Tensor:
    numeric = pd.to_numeric(values, errors="raise").to_numpy()
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError(f"{column_name} values must be finite integers")
    label_to_position = {label: index for index, label in enumerate(labels)}
    unknown = set(numeric.astype(np.int64).tolist()) - set(label_to_position)
    if unknown:
        raise ValueError(
            f"Input contains unknown {column_name} values: {sorted(unknown)}"
        )
    return torch.tensor(
        [label_to_position[int(value)] for value in numeric],
        dtype=torch.long,
        device=device,
    )


def aggregate_csv(
    data: pd.DataFrame,
    by_travel_type: bool = False,
    station_ids: list[int] | None = None,
    type_ids: list[int] | None = None,
    device: torch.device | str | None = None,
) -> pd.Series:
    """Aggregate route weights with Torch on the selected device."""
    route_columns = ["Origin", "End"]
    group_columns = ["Type", *route_columns] if by_travel_type else route_columns
    if by_travel_type and "Type" not in data.columns:
        raise ValueError("CSV is missing the Type column")
    missing_columns = set(route_columns) - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"CSV is missing route columns: {sorted(missing_columns)}"
        )
    if station_ids is None:
        stations = pd.concat([data["Origin"], data["End"]]).dropna().unique()
        station_ids = sorted(int(value) for value in stations)
    if not station_ids:
        raise ValueError("Station IDs must be non-empty")
    if by_travel_type and type_ids is None:
        type_ids = sorted(int(value) for value in data["Type"].dropna().unique())
    if by_travel_type and not type_ids:
        raise ValueError("Type IDs must be non-empty")
    if device is None:
        device = require_cuda()
    else:
        device = torch.device(device)

    origins = _integer_labels(data["Origin"], station_ids, "station", device)
    destinations = _integer_labels(data["End"], station_ids, "station", device)
    num_stations = len(station_ids)
    route_keys = origins * num_stations + destinations
    if by_travel_type:
        type_positions = _integer_labels(data["Type"], type_ids, "travel type", device)
        route_keys = type_positions * (num_stations * num_stations) + route_keys

    if "num_travels" in data.columns:
        weights = pd.to_numeric(data["num_travels"], errors="raise").to_numpy(
            dtype=np.float64, copy=True
        )
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Travel weights must be finite and non-negative")
        weight_tensor = torch.as_tensor(
            weights, dtype=torch.float64, device=device
        )
    else:
        weight_tensor = torch.ones(
            len(data), dtype=torch.float64, device=device
        )

    unique_keys, inverse = torch.unique(
        route_keys, sorted=True, return_inverse=True
    )
    sums = torch.zeros(
        unique_keys.numel(), dtype=weight_tensor.dtype, device=device
    )
    sums.index_add_(0, inverse, weight_tensor)
    keys_cpu = unique_keys.cpu().tolist()
    sums_cpu = sums.cpu().tolist()

    if by_travel_type:
        routes_per_type = num_stations * num_stations
        index_arrays = [
            [type_ids[key // routes_per_type] for key in keys_cpu],
            [station_ids[(key % routes_per_type) // num_stations] for key in keys_cpu],
            [station_ids[key % num_stations] for key in keys_cpu],
        ]
    else:
        index_arrays = [
            [station_ids[key // num_stations] for key in keys_cpu],
            [station_ids[key % num_stations] for key in keys_cpu],
        ]
    index = pd.MultiIndex.from_arrays(index_arrays, names=group_columns)
    return pd.Series(sums_cpu, index=index, name="num_travels")


def aggregate_aggregations(
    per_file: pd.DataFrame,
    station_ids: list[int],
    type_ids: list[int] | None = None,
    device: torch.device | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return complete per-file proportions and their unweighted mean."""
    route_columns = ["Origin", "End"]
    has_types = "Type" in per_file.columns
    if has_types and not type_ids:
        type_ids = sorted(int(value) for value in per_file["Type"].unique())
    if not station_ids:
        raise ValueError("Station IDs must be non-empty")
    if has_types and not type_ids:
        raise ValueError("Type IDs must be non-empty")
    if device is None:
        device = require_cuda()
    else:
        device = torch.device(device)

    group_columns = ["Type", *route_columns] if has_types else route_columns
    files = per_file["file"].drop_duplicates().tolist()
    if not files:
        raise ValueError("Files and stations must both be non-empty")

    file_positions = {name: index for index, name in enumerate(files)}
    file_index = torch.tensor(
        [file_positions[name] for name in per_file["file"]],
        dtype=torch.long,
        device=device,
    )
    origins = _integer_labels(per_file["Origin"], station_ids, "station", device)
    destinations = _integer_labels(per_file["End"], station_ids, "station", device)
    num_stations = len(station_ids)
    grid_shape = [len(files)]
    index = file_index
    if has_types:
        type_positions = _integer_labels(
            per_file["Type"], type_ids, "travel type", device
        )
        num_types = len(type_ids)
        grid_shape.append(num_types)
        index = index * num_types + type_positions
    index = index * num_stations + origins
    index = index * num_stations + destinations
    grid_shape.extend([num_stations, num_stations])

    weights = pd.to_numeric(per_file["num_travels"], errors="raise").to_numpy(
        dtype=np.float64, copy=True
    )
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Travel weights must be finite and non-negative")
    weight_tensor = torch.as_tensor(weights, dtype=torch.float64, device=device)
    dense = torch.zeros(
        int(np.prod(grid_shape)), dtype=torch.float64, device=device
    )
    dense.index_add_(0, index, weight_tensor)
    dense = dense.reshape(grid_shape)

    reduction_dimensions = tuple(range(1, dense.ndim))
    file_totals = dense.sum(dim=reduction_dimensions)
    if (file_totals <= 0).any():
        raise ValueError("Every input file must contain at least one travel")
    proportions = dense / file_totals.reshape(
        [len(files)] + [1] * (dense.ndim - 1)
    )
    overall = proportions.mean(dim=0)

    file_column: list[str] = []
    type_column: list[int] = []
    origin_column: list[int] = []
    end_column: list[int] = []
    for file_name in files:
        for type_id in type_ids if has_types else [None]:
            for origin in station_ids:
                for destination in station_ids:
                    file_column.append(file_name)
                    if has_types:
                        type_column.append(type_id)
                    origin_column.append(origin)
                    end_column.append(destination)

    complete_data: dict[str, list | np.ndarray] = {
        "file": file_column,
    }
    overall_data: dict[str, list | np.ndarray] = {}
    if has_types:
        complete_data["Type"] = type_column
        overall_data["Type"] = type_column[: len(type_ids) * num_stations**2]
    complete_data["Origin"] = origin_column
    complete_data["End"] = end_column
    overall_data["Origin"] = origin_column[: len(station_ids) ** 2] * (
        len(type_ids) if has_types else 1
    )
    overall_data["End"] = end_column[: len(station_ids) ** 2] * (
        len(type_ids) if has_types else 1
    )
    complete_data["num_travels"] = proportions.reshape(-1).cpu().numpy()
    overall_data["num_travels"] = overall.reshape(-1).cpu().numpy()
    return pd.DataFrame(complete_data), pd.DataFrame(overall_data)


def aggregate_folder(
    input_folder: Path,
    station_ids: list[int] | None = None,
    type_ids: list[int] | None = None,
    by_travel_type: bool = False,
    device: torch.device | str | None = None,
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
            station_ids=station_ids,
            type_ids=type_ids,
            device=device,
        ).reset_index()
        if summary.empty:
            raise ValueError(f"No travels found in {csv_file}")
        summary.insert(0, "file", csv_file.stem)
        summaries.append(summary)

    per_file = pd.concat(summaries, ignore_index=True)
    if station_ids is None:
        max_station = int(max(per_file["Origin"].max(), per_file["End"].max()))
        station_ids = list(range(max_station + 1))
    return aggregate_aggregations(
        per_file,
        station_ids,
        type_ids=type_ids,
        device=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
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
                PROJECT_ROOT / relative.parts[0] / relative.parts[1] / "data"
            )
        else:
            dataset_folder = DEFAULT_DATASET
    except ValueError:
        dataset_folder = DEFAULT_DATASET

    input_folder = args.input_folder or dataset_folder / "simulated_results"
    output_folder = dataset_folder / "aggregation_results"
    config = read_config(str(config_path))
    station_ids = list(range(config["simulation_metadata"]["num_stations"]))
    type_ids = config["state"]["environment"]["type_travel"]["value"]
    device = require_cuda()
    per_file, overall = aggregate_folder(
        input_folder,
        station_ids=station_ids,
        device=device,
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
            device=device,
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
