# functions that initialize properties of agents/objects

import math
import torch
from agent_torch.core.registry import Registry
from agent_torch.core.helpers import random_normal, discrete_sample
import pandas as pd

dtype_dict = {"int": torch.int32, "float": torch.float32}


@Registry.register_helper("random_float", "initialization")
def random_float(shape, params):
    """
    Generates a `Tensor` of the given shape, with random floating point
    numbers in between and including the lower and upper limit.
    """

    max = params["upper_limit"] + 1  # include max itself.
    min = params["lower_limit"]

    # torch.rand returns a tensor of the given shape, filled with
    # floating point numbers in the range (0, 1]. multiplying the
    # tensor by max - min and adding the min value ensure it's
    # within the given range.
    tens = (max - min) * torch.rand(shape) + min

    return tens

@Registry.register_helper("random_int", "initialization")
def random_int(shape, params):
    """
    Generates a `Tensor` of the given shape, with random integers in
    between and including the lower and upper limit.
    """

    max = math.floor(params["upper_limit"])  # does not include max itself.
    min = math.floor(params["lower_limit"])

    # torch.randint returns the tensor we need.
    tens = torch.randint(min, max, shape)

    return tens

@Registry.register_helper("random_probs", "initialization")
def random_probs(shape, params):
    """
    Generates a `Tensor` of the given shape, with random probabilities 
    adding to onefor each row.
    """
    
    tens = torch.softmax(random_normal(shape, params), -1)

    return tens

@Registry.register_helper("custom_discrete_sampling", "initialization")
def custom_discrete_sampling(shape, params):
    """
    Generates a `Tensor` of the given shape, each value sampled 
    from the given probabilities.
    """
    
    tens = torch.argmax(discrete_sample(shape, params)) + 1

    return tens

@Registry.register_helper("zeros", "initialization")
def zeros(shape, params):
    processed_shape = [s for s in shape]
    value = torch.zeros(size=processed_shape, dtype=dtype_dict[params["dtype"]])
    return value

@Registry.register_helper("read_from_file", "initialization")
def read_from_file(shape, params):
    file_path = params["file_path"]

    if file_path[-3:] == "csv":
        data = pd.read_csv(file_path)

    data_values = data.values
    assert data_values.shape == tuple(shape)

    data_tensor = torch.from_numpy(data_values)

    return data_tensor