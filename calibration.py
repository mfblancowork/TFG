import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from agent_torch.core import Registry, Runner
from agent_torch.core.helpers import read_config

import init_functions  # Register initialization helpers.
import substeps  # Register AgentTorch substeps.


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
DEFAULT_TARGET = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "aggregation_results"
    / "overall_aggregation.csv"
)


def load_target_data(
    target_path: Path,
    type_ids: list[int],
    num_stations: int,
) -> torch.Tensor:
    route_columns = ["Type", "Origin", "End"]
    target_frame = pd.read_csv(target_path)
    if not set(route_columns + ["num_travels"]).issubset(target_frame.columns):
        raise ValueError(f"Target CSV has an unexpected schema: {target_path}")
    if target_frame.duplicated(route_columns).any():
        raise ValueError("Target CSV contains duplicate type/route combinations")

    route_index = pd.MultiIndex.from_product(
        [type_ids, range(num_stations), range(num_stations)],
        names=route_columns,
    )
    keyed_target = target_frame.set_index(route_columns)["num_travels"]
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
    return values


def run_simulation(runner: Runner) -> torch.Tensor:
    learnable_parameters = runner.initializer.parameters_dict
    runner.reset_state()
    runner.initializer.parameters_dict = learnable_parameters
    # AgentTorch deep-copies non-dict state values, which would detach its ParameterDict.
    runner.state["parameters"] = {
        name: parameter for name, parameter in learnable_parameters.items()
    }
    num_steps = runner.config["simulation_metadata"]["num_steps_per_episode"]
    runner.step(num_steps)

    counts = runner.state["environment"]["travel_counts"]
    return counts.reshape(-1) / counts.sum().clamp_min(1e-8)


def calibration_step(
    runner: Runner,
    optimizer: optim.Optimizer,
    target_data: torch.Tensor,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    target_data = target_data*100000.0
    predictions = run_simulation(runner)*100000.0
    if predictions.shape != target_data.shape:
        raise ValueError(
            f"Prediction shape {tuple(predictions.shape)} does not match "
            f"target shape {tuple(target_data.shape)}"
        )

    loss = F.mse_loss(predictions, target_data)
    if not loss.requires_grad:
        raise RuntimeError("Calibration loss is disconnected from model parameters")
    loss.backward()
    if not any(parameter.grad is not None for parameter in runner.parameters()):
        raise RuntimeError("Calibration produced no parameter gradients")

    optimizer.step()
    return loss.item()


def calibrate_model(
    config_path: Path,
    target_path: Path,
    num_epochs: int,
    learning_rate: float,
) -> torch.Tensor:
    config = read_config(str(config_path))
    metadata = config["simulation_metadata"]
    type_ids = config["state"]["environment"]["type_travel"]["value"]
    target_data = load_target_data(
        target_path,
        type_ids=type_ids,
        num_stations=metadata["num_stations"],
    )

    runner = Runner(config, Registry())
    runner.init()
    target_data = target_data.to(runner.device)
    optimizer = optim.Adam(runner.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        loss = calibration_step(runner, optimizer, target_data)
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {loss:.8f}")

    probabilities = torch.softmax(
        runner.initializer.parameters_dict[
            "environment_type_of_travel_logits"
        ].detach(),
        dim=-1,
    ).cpu()

    type_ids = config["state"]["environment"]["type_travel"]["value"]
    output_path = (
        PROJECT_ROOT
        / "data"
        / "synthetic"
        / "calibrated_travel_type_probabilities.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        probabilities.numpy(),
        columns=[f"type_{type_id}" for type_id in type_ids],
    ).to_csv(output_path, index=False)

    print("Calibrated type probabilities:")
    print(probabilities)
    return probabilities


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    args = parser.parse_args()
    calibrate_model(
        config_path=args.config,
        target_path=args.target,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
