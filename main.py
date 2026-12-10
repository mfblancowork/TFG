# main.py
# runs the simulation

import argparse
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

#total_travels = torch.zeros((10000, 5))

for episode in range(num_episodes):
    runner.reset()

    for step in trange(num_steps_per_episode, desc=f":: running simulation {episode}"):
        runner.step(1)
        print(runner.state_trajectory[-1][-1]['objects']['station']['number_bikes'])

print(":: execution completed")