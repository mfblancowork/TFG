import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import trange

from agent_torch.core import Registry, Runner
from agent_torch.core.helpers import read_config

import init_functions  # Register initialization helpers.
import substeps  # Register AgentTorch substeps.


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "synthetic"
    / "experiment_set_2"
    / "data"
    / "simulated_results"
)


def dataset_folder(config_path: Path) -> Path:
    resolved = config_path.resolve()
    try:
        relative = resolved.relative_to(PROJECT_ROOT)
    except ValueError:
        return PROJECT_ROOT / "synthetic" / "experiment_set_1" / "data"
    if (
        len(relative.parts) >= 2
        and relative.parts[0] in {"synthetic", "real_case"}
        and relative.parts[1].startswith("experiment_set_")
    ):
        return PROJECT_ROOT / relative.parts[0] / relative.parts[1] / "data"
    return PROJECT_ROOT / "synthetic" / "experiment_set_1" / "data"


def travel_counts_to_dataframe(
    travel_counts: torch.Tensor,
) -> pd.DataFrame:
    if travel_counts.ndim != 3:
        raise ValueError(
            "Expected travel counts shaped [types, origins, destinations]"
        )

    _, num_origins, num_destinations = travel_counts.shape
    route_index = pd.MultiIndex.from_product(
        [
            range(num_origins),
            range(num_destinations),
        ],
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    config = read_config(str(args.config))
    output_folder = dataset_folder(args.config) / "simulated_results"
    metadata = config["simulation_metadata"]
    num_episodes = metadata["num_episodes"]
    num_steps_per_episode = metadata["num_steps_per_episode"]

    runner = Runner(config, Registry())
    runner.init()
    output_folder.mkdir(parents=True, exist_ok=True)

    print(":: preparing simulation...")
    for episode in range(num_episodes):
        runner.reset()
        for _ in trange(
            num_steps_per_episode,
            desc=f":: running simulation {episode}",
        ):
            runner.step(1)

        counts = runner.state["environment"]["travel_counts"]
        output_path = output_folder / f"all_travels_episode_{episode}.csv"
        travel_counts_to_dataframe(counts).to_csv(output_path, index=False)
        print(f"Saved episode counts to {output_path}")

    print(":: execution completed")


if __name__ == "__main__":
    main()
