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
OUTPUT_FOLDER = PROJECT_ROOT / "data" / "synthetic" / "simulated_results"


def travel_counts_to_dataframe(
    travel_counts: torch.Tensor,
    type_ids: list[int],
) -> pd.DataFrame:
    if travel_counts.ndim != 3:
        raise ValueError(
            "Expected travel counts shaped [types, origins, destinations]"
        )

    num_types, num_origins, num_destinations = travel_counts.shape
    if len(type_ids) != num_types:
        raise ValueError(
            f"Expected {num_types} configured travel types, found {len(type_ids)}"
        )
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
    metadata = config["simulation_metadata"]
    num_episodes = metadata["num_episodes"]
    num_steps_per_episode = metadata["num_steps_per_episode"]
    type_ids = config["state"]["environment"]["type_travel"]["value"]

    runner = Runner(config, Registry())
    runner.init()
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    print(":: preparing simulation...")
    for episode in range(num_episodes):
        runner.reset()
        for _ in trange(
            num_steps_per_episode,
            desc=f":: running simulation {episode}",
        ):
            runner.step(1)

        counts = runner.state["environment"]["travel_counts"]
        output_path = OUTPUT_FOLDER / f"all_travels_episode_{episode}.csv"
        travel_counts_to_dataframe(counts, type_ids).to_csv(
            output_path, index=False
        )
        print(f"Saved episode counts to {output_path}")

    print(":: execution completed")


if __name__ == "__main__":
    main()
