import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import trange

from agent_torch.core import Registry
from agent_torch.core.helpers import read_config

from device import require_cuda
from memory_runner import GpuRunner
import init_functions  # Register initialization helpers.
import substeps  # Register AgentTorch substeps.


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"
DEFAULT_DATASET = PROJECT_ROOT / "real_case" / "data" / "processed"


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


def travel_counts_to_dataframe(
    travel_counts: torch.Tensor,
    type_ids: list[int] | None = None,
) -> pd.DataFrame:
    if travel_counts.ndim != 3:
        raise ValueError(
            "Expected travel counts shaped [types, origins, destinations]"
        )

    num_types, num_origins, num_destinations = travel_counts.shape
    if type_ids is not None and len(type_ids) != num_types:
        raise ValueError(
            f"Expected {num_types} travel type IDs, got {len(type_ids)}"
        )
    if type_ids is None:
        route_index = pd.MultiIndex.from_product(
            [range(num_origins), range(num_destinations)],
            names=["Origin", "End"],
        )
        return pd.DataFrame(
            {
                "num_travels": (
                    travel_counts.sum(dim=0).detach().cpu().reshape(-1).numpy()
                )
            },
            index=route_index,
        ).reset_index()

    route_index = pd.MultiIndex.from_product(
        [
            type_ids,
            range(num_origins),
            range(num_destinations),
        ],
        names=["Type", "Origin", "End"],
    )
    return pd.DataFrame(
        {
            "num_travels": (
                travel_counts.detach().cpu().reshape(-1).numpy()
            )
        },
        index=route_index,
    ).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    config = read_config(str(args.config))
    require_cuda()
    output_folder = dataset_folder(args.config) / "simulated_results"
    metadata = config["simulation_metadata"]
    num_episodes = metadata["num_episodes"]
    num_steps_per_episode = metadata["num_steps_per_episode"]
    type_ids = config["state"]["environment"]["type_travel"]["value"]

    runner = GpuRunner(config, Registry())
    runner.init()
    runner_device = runner.initializer.device
    if runner_device.type != "cuda":
        raise RuntimeError(
            f"AgentTorch initialized on {runner_device}; CUDA is required"
        )
    output_folder.mkdir(parents=True, exist_ok=True)

    print(":: preparing simulation...")
    for episode in trange(num_episodes, desc=f":: running simulation"):
        runner.reset()
        with torch.no_grad():
            runner.step(num_steps_per_episode)

        counts = runner.state["environment"]["travel_counts"]
        output_path = output_folder / f"all_travels_episode_{episode}.csv"
        travel_counts_to_dataframe(counts).to_csv(output_path, index=False)
        typed_output_path = (
            output_folder / f"all_travels_by_type_episode_{episode}.csv"
        )
        travel_counts_to_dataframe(counts, type_ids=type_ids).to_csv(
            typed_output_path,
            index=False,
        )

    print(":: execution completed")


if __name__ == "__main__":
    main()
