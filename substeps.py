import os
import sys

from agent_torch.core import Runner, Registry
from agent_torch.core.substep import SubstepObservation, SubstepAction, SubstepTransition
from agent_torch.core.helpers import get_by_path, read_config, read_from_file, discrete_sample, constant, zeros, logical_or

# import all external libraries that we need.

import math
import torch
import re
import random
import argparse
import numpy as np
import torch.nn as nn
import networkx as nx
import osmnx as ox
from tqdm import trange

# define the helper functions we need.

def get_var(state, var):
  """
    Retrieves a value from the current state of the model.
  """
  return get_by_path(state, re.split('/', var))

# define all the helper functions we need.

# define a function to retrieve the input required
def get_sample_users_input(state, input_variables):
    n_users = get_var(state, input_variables['n_users'])
    n_travels = get_var(state, input_variables['n_travels'])
    travelling = get_var(state, input_variables['travelling'])
    
    return n_users, n_travels, travelling

def get_choose_type_input(state, input_variables):
    age_group = get_var(state, input_variables['age_group'])
    probs = get_var(state, input_variables['probs'])
    travelling = get_var(state, input_variables['travelling'])
    
    return travelling, probs, age_group

def get_define_type_input(state, input_variables):
    travelling = get_var(state, input_variables['travelling'])
    
    return travelling

def get_find_bike_input(state, input_variables):
    user_pos = get_var(state, input_variables['user_position'])
    num_bikes = get_var(state, input_variables['bikes_per_station'])
    travelling = get_var(state, input_variables['travelling'])
    
    return travelling, user_pos, num_bikes

def get_choose_target_input(state, input_variables):
    travelling = get_var(state, input_variables['travelling'])
    user_pos = get_var(state, input_variables['user_position'])
    prev_commute = get_var(state, input_variables['prev_commute'])
    prefs = get_var(state, input_variables['station_prefs'])
    house = get_var(state, input_variables['house'])
    work = get_var(state, input_variables['work'])
    popularity = get_var(state, input_variables['station_pop'])
    travel_list = get_var(state, input_variables['travel_list'])
    
    return travelling, user_pos, prev_commute, prefs, house, work, popularity, travel_list

def get_travel_input(state, input_variables):
    user_pos = get_var(state, input_variables['user_position'])
    num_bikes = get_var(state, input_variables['bikes_per_station'])
    prev_commute = get_var(state, input_variables['prev_commute'])
    travel_list = get_var(state, input_variables['travel_list'])
    
    return user_pos, num_bikes, prev_commute, travel_list


def _sample_categorical(logits):
    sample = torch.nn.functional.gumbel_softmax(logits, tau=0.1, hard=True)
    return torch.argmax(sample)


@Registry.register_substep("sample_users", "transition")
class SampleUsers(SubstepTransition):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)

  def forward(self, state, action):
    n_users, n_travels, travelling = get_sample_users_input(state, self.input_variables)

    travelling = zeros(travelling.shape, {"dtype": "float"})

    p = 1/n_users

    n_users = int(n_users[0])
    n_travels = int(n_travels[0])

    for i in range(n_travels):
      travelling = logical_or(discrete_sample(p, (n_users)), travelling)

    return { self.output_variables[0]: travelling }

@Registry.register_substep("choose_type_travel", "policy")
class ChooseTypeTravel(SubstepAction):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)

  def forward(self, state, observations):
    travelling, probs, age_group = get_choose_type_input(state, self.input_variables)

    for i in range(len(travelling)):
      if travelling[i]:
        travelling[i] = _sample_categorical(torch.log(probs[age_group[i]])) + 1

    return { self.output_variables[0]: travelling }

@Registry.register_substep("define_type", "transition")
class DefineType(SubstepTransition):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)

  def forward(self, state, action):
    travelling = get_define_type_input(state, self.input_variables)

    travelling = action["user"]["travelling"]

    return { self.output_variables[0]: travelling }

@Registry.register_substep("find_bike", "observation")
class FindBike(SubstepObservation):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)

  def forward(self, state):
    travelling, user_pos, num_bikes = get_find_bike_input(state, self.input_variables)

    _bikes = zeros(num_bikes.shape, {"dtype": "float"}).copy_(num_bikes)

    can_travel = zeros(travelling.shape, {"dtype": "float"})

    for i in range(len(travelling)):
      if travelling[i]:
        if _bikes[user_pos[i]] > 0:
          _bikes[user_pos[i]] -= 1
          can_travel[i] = 1
          
    return { self.output_variables[0]: can_travel }

@Registry.register_substep("choose_target", "policy")
class ChooseTarget(SubstepAction):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)

  def forward(self, state, observations):
    travelling, user_pos, prev_commute, prefs, house, work, popularity, travel_list = get_choose_target_input(state, self.input_variables)
    n = 0

    travel_list = zeros(travel_list.shape, {"dtype": "float"})

    can_travel = observations['can_travel']

    travelling = torch.where(can_travel > 0, travelling, torch.zeros_like(travelling))

    for i in range(len(travelling)):
      if travelling[i] == 1:
        target = user_pos[i]

        travel_list[n,0] = i
        travel_list[n,1] = 1
        travel_list[n,2] = user_pos[i]
        travel_list[n,3] = target
        travel_list[n,4] = 1
        n += 1

      elif travelling[i] == 2:
        if prev_commute[i] == house[i] and user_pos[i] != work[i]:
          target = work[i]
        elif prev_commute[i] == work[i] and user_pos[i] != house[i]:
          target = house[i]
        elif user_pos[i] != work[i]:
          target = work[i]
        else:
          target = house[i]

        travel_list[n,0] = i
        travel_list[n,1] = 2
        travel_list[n,2] = user_pos[i]
        travel_list[n,3] = target
        travel_list[n,4] = 1
        n += 1

      elif travelling[i] == 3:
        target = _sample_categorical(popularity + prefs[i])

        travel_list[n,0] = i
        travel_list[n,1] = 3
        travel_list[n,2] = user_pos[i]
        travel_list[n,3] = target
        travel_list[n,4] = 1
        n += 1

    return { self.output_variables[0]: travel_list }

  @Registry.register_substep("travel", "transition")
  class Travel(SubstepTransition):
    def __init__(self, *args, **kwargs):
      super().__init__(*args, **kwargs)

    def forward(self, state, action):
      user_pos, num_bikes, prev_commute, travel_list = get_travel_input(state, self.input_variables)

      travel_list = action['user']['travel_list']

      for user, type, start, end, valid in travel_list:
        if int(valid) == 1:
          user_pos[int(user)] = end
          num_bikes[int(start)] -= 1
          num_bikes[int(end)] += 1
          if int(type) == 2:
            prev_commute[int(user)] = end

      return { 
        self.output_variables[0]: user_pos,
        self.output_variables[1]: num_bikes,
        self.output_variables[2]: prev_commute,
        self.output_variables[3]: travel_list
        }