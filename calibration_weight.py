import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from agent_torch.core import Registry
from agent_torch.core.helpers import read_config

from memory_runner import MemoryRunner

import init_functions  # Register initialization helpers.
import substeps  # Register AgentTorch substeps.


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
DEFAULT_DATASET = (
    PROJECT_ROOT
    / "real_case"
    / "data"
    / "processed"
)
DEFAULT_TARGET = DEFAULT_DATASET / "overall_aggregation_2022.csv"


def dataset_folder(config_path: Path) -> Path:
    resolved = config_path.resolve()
    try:
        relative = resolved.relative_to(PROJECT_ROOT)
    except ValueError:
        return DEFAULT_DATASET
    if (
        len(relative.parts) >= 2
        and relative.parts[0] in {"synthetic", "real_case"}
        and relative.parts[1].startswith("experiment_set_")
    ):
        return PROJECT_ROOT / relative.parts[0] / relative.parts[1] / "data"
    return DEFAULT_DATASET


def load_target_data(
    target_path: Path,
    num_stations: int,
    type_ids: list[int] | None = None,
) -> torch.Tensor:
    route_columns = ["Origin", "End"]
    target_frame = pd.read_csv(target_path)
    by_travel_type = type_ids is not None
    required_columns = route_columns + ["num_travels"]
    if by_travel_type:
        required_columns.append("Type")
    if not set(required_columns).issubset(target_frame.columns):
        raise ValueError(f"Target CSV has an unexpected schema: {target_path}")

    index_columns = ["Type", *route_columns] if by_travel_type else route_columns
    index_values = [type_ids, range(num_stations), range(num_stations)] if by_travel_type else [
        range(num_stations),
        range(num_stations),
    ]
    route_index = pd.MultiIndex.from_product(index_values, names=index_columns)
    keyed_target = target_frame.groupby(index_columns)["num_travels"].sum()
    unexpected_routes = keyed_target.index.difference(route_index)
    if not unexpected_routes.empty:
        raise ValueError(
            f"Target CSV contains routes outside the configured grid: "
            f"{unexpected_routes.tolist()[:5]}"
        )
    target = keyed_target.reindex(route_index, fill_value=0)
    values = torch.as_tensor(
        target.to_numpy(copy=True), dtype=torch.float32
    )
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError("Target proportions must be finite and non-negative")
    if not torch.isclose(values.sum(), torch.tensor(1.0), atol=1e-5):
        raise ValueError("Target proportions must sum to one")
    return values.reshape(
        (len(type_ids), num_stations, num_stations)
        if by_travel_type
        else (num_stations, num_stations)
    )


def run_simulation(
    runner: MemoryRunner,
    by_travel_type: bool = False,
) -> torch.Tensor:
    learnable_parameters = runner.initializer.parameters_dict
    runner.reset_state()
    runner.initializer.parameters_dict = learnable_parameters
    runner.state["parameters"] = {
        name: parameter for name, parameter in learnable_parameters.items()
    }
    num_steps = runner.config["simulation_metadata"]["num_steps_per_episode"]
    runner.step(num_steps)

    counts = runner.state["environment"]["travel_counts"]
    if not by_travel_type:
        counts = counts.sum(dim=0)
    return counts / counts.sum().clamp_min(1e-8)


def calibration_step(
    runner: MemoryRunner,
    optimizer: optim.Optimizer,
    target_data: torch.Tensor,
    weights: torch.Tensor,
    by_travel_type: bool = False,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    target_data = target_data*100000.0
    predictions = run_simulation(
        runner,
        by_travel_type=by_travel_type,
    ) * 100000.0
    if predictions.shape != target_data.shape:
        raise ValueError(
            f"Prediction shape {tuple(predictions.shape)} does not match "
            f"target shape {tuple(target_data.shape)}"
        )

    loss = F.mse_loss(predictions, target_data, weight=weights)
    if not loss.requires_grad:
        raise RuntimeError("Calibration loss is disconnected from model parameters")
    loss.backward()
    if not any(parameter.grad is not None for parameter in runner.parameters()):
        raise RuntimeError("Calibration produced no parameter gradients")

    optimizer.step()
    return loss.item()


def save_loss_figure(losses: list[float], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    try:
        axis.plot(range(1, len(losses) + 1), losses)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.set_title("Calibration loss evolution")
        axis.grid(True)
        figure.savefig(output_path, bbox_inches="tight")
    finally:
        plt.close(figure)


def calibrate_model(
    config_path: Path,
    target_path: Path,
    num_epochs: int,
    learning_rate: float,
    num_calibrations: float,
    save_loss_figures: bool = False,
    loss_matrix: str = "route",
) -> torch.Tensor:
    config = read_config(str(config_path))
    metadata = config["simulation_metadata"]
    if loss_matrix not in {"route", "travel-type"}:
        raise ValueError("loss_matrix must be 'route' or 'travel-type'")
    type_ids = (
        config["state"]["environment"]["type_travel"]["value"]
        if loss_matrix == "travel-type"
        else None
    )
    weights = torch.Tensor(pd.read_csv("real_case/data/processed/distance.csv").to_numpy())
    target_data = load_target_data(
        target_path,
        num_stations=metadata["num_stations"],
        type_ids=type_ids,
    )
    for run in range(num_calibrations):

        runner = MemoryRunner(config, Registry())
        runner.init()
        target_data = target_data.to(runner.device)
        optimizer = optim.Adam(runner.parameters(), lr=learning_rate)

        losses = []
        for epoch in range(num_epochs):
            loss = calibration_step(
                runner,
                optimizer,
                target_data,
                weights,
                by_travel_type=loss_matrix == "travel-type",
            )
            losses.append(loss)
            print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {loss:.8f}")

        probabilities = torch.softmax(
            runner.initializer.parameters_dict[
                "environment_type_of_travel_logits"
            ].detach(),
            dim=-1,
        ).cpu()
        age_group_probabilities = torch.softmax(
            runner.initializer.parameters_dict[
                "environment_age_group_prob"
            ].detach(),
            dim=-1,
        ).cpu()

        type_ids = config["state"]["environment"]["type_travel"]["value"]
        string = "calibrated_travel_type_probabilities" + str(run) + ".csv"
        resolved_config = config_path.resolve()
        if (
            resolved_config.parent.name.startswith("experiment_")
            and resolved_config.parent.parent.name == "calibration_results"
        ):
            output_folder = resolved_config.parent
        else:
            output_folder = (
                PROJECT_ROOT
                / "real_case"
                / "experiment_set_1"
                / "experiment_2"
            )
        output_path = output_folder / Path(string)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if save_loss_figures:
            save_loss_figure(
                losses,
                output_folder / f"loss_evolution_run_{run}.png",
            )
        pd.DataFrame(
            probabilities.numpy(),
            columns=[f"type_{type_id}" for type_id in type_ids],
        ).to_csv(output_path, index=False)
        age_group_output_path = (
            output_folder / f"calibrated_age_group_probabilities{run}.csv"
        )
        pd.DataFrame(
            {
                "age_group": config["state"]["environment"]["age_groups"][
                    "value"
                ],
                "probability": age_group_probabilities.numpy(),
            }
        ).to_csv(age_group_output_path, index=False)

        print("Calibrated type probabilities:")
        print(probabilities)
        print("Calibrated age group probabilities:")
        print(age_group_probabilities)

    return probabilities


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--target", type=Path)
    parser.add_argument(
        "--loss-matrix",
        choices=("route", "travel-type"),
        default="route",
        help="Use the 10x10 route matrix or the 3x10x10 typed route matrix",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--save-loss-figures",
        action="store_true",
        help="Save a loss evolution figure for each calibration run",
    )
    args = parser.parse_args()
    target_path = args.target or (
        dataset_folder(args.config)
        / "aggregation_results"
        / (
            "overall_aggregation_by_type.csv"
            if args.loss_matrix == "travel-type"
            else "overall_aggregation.csv"
        )
    )
    calibrate_model(
        config_path=args.config,
        target_path=target_path,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        num_calibrations=args.runs,
        save_loss_figures=args.save_loss_figures,
        loss_matrix=args.loss_matrix,
    )


if __name__ == "__main__":
    main()
