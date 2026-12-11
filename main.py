# main.py
# runs the simulation

import argparse
import pandas as pd
from tqdm import trange

from agent_torch.core import Registry, Runner
from agent_torch.core.helpers import read_config, read_from_file, grid_network
from substeps import *
from init_functions import *

print(":: execution started")

parser = argparse.ArgumentParser()
parser.add_argument("-c", "--config", help="path to yaml config file")
config_file = parser.parse_args().config

config = read_config(config_file)
metadata = config.get("simulation_metadata")
num_episodes = metadata.get("num_episodes")
num_steps_per_episode = metadata.get("num_steps_per_episode")

registry = Registry()

runner = Runner(config, registry)
runner.init()

print(":: preparing simulation...")

for episode in range(num_episodes):
    runner.reset()

    travel_records = []

    for step in trange(num_steps_per_episode, desc=f":: running simulation {episode}"):
        runner.step(1)
        for user, type, origin, end, valid in runner.state_trajectory[-1][-1]['environment']['travel_list']:
            if valid:
                travel_records.append({
                    "User": int(user),
                    "Type": int(type),
                    "Origin": int(origin),
                    "End": int(end),
                })

    string = "data/synthetic/generated_results/all_travels_episode_" + str(episode) + ".csv"

    pd.DataFrame(
        travel_records,
        columns=["User", "Type", "Origin", "End"],
    ).to_csv(string, index=False)

print(":: execution completed")