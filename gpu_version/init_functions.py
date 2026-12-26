# functions that initialize properties of agents/objects

import math
from pathlib import Path
import torch
from agent_torch.core.registry import Registry
import pandas as pd

dtype_dict = {"int": torch.int32, "float": torch.float32}
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_data_path(file_path):
    path = Path(file_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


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
    between and including the lower limit.
    """

    max = math.floor(params["upper_limit"])  # does not include max itself.
    min = math.floor(params["lower_limit"])

    if isinstance(shape, int):
        shape = (shape,)

    # torch.randint returns the tensor we need.
    tens = torch.randint(min, max, shape)

    return tens

@Registry.register_helper("random_probs", "initialization")
def random_probs(shape, params):
    """
    Generates a `Tensor` of the given shape, with random probabilities
    adding to one for each row.
    """
    parameter = next(
        (
            value
            for value in params.values()
            if isinstance(value, torch.Tensor)
        ),
        None,
    )
    device = parameter.device if parameter is not None else None
    dtype = parameter.dtype if parameter is not None else torch.get_default_dtype()
    mu = torch.as_tensor(params["mu"], dtype=dtype, device=device)
    sigma = torch.as_tensor(params["sigma"], dtype=dtype, device=device)
    noise = torch.randn(tuple(shape), dtype=dtype, device=device)
    return torch.softmax(mu + sigma * noise, dim=-1)

@Registry.register_helper("custom_discrete_sampling", "initialization")
def custom_discrete_sampling(shape, params):
    """
    Generates a `Tensor` of the given shape, each value sampled
    from the given probabilities.
    """

    output_shape = (shape,) if isinstance(shape, int) else tuple(shape)
    probabilities = params["probabilities"]
    samples = torch.multinomial(
        probabilities,
        num_samples=math.prod(output_shape),
        replacement=True,
    )
    return samples.reshape(output_shape)

@Registry.register_helper("zeros", "initialization")
def zeros(shape, params):
    processed_shape = tuple(shape)
    value = torch.zeros(size=processed_shape, dtype=dtype_dict[params["dtype"]])
    return value


@Registry.register_helper("read_from_file", "initialization")
def read_from_file(shape, params):
    file_path = resolve_data_path(params["file_path"])
    if not file_path.is_file():
        raise FileNotFoundError(f"Initialization file not found: {file_path}")
    if file_path.suffix.lower() != ".csv":
        raise ValueError(f"Unsupported initialization file: {file_path}")
    data = pd.read_csv(file_path)
    return torch.as_tensor(data.to_numpy(copy=True)).squeeze()


@Registry.register_helper("read_float_from_file", "initialization")
def read_float_from_file(shape, params):
    file_path = resolve_data_path(params["file_path"])
    if not file_path.is_file():
        raise FileNotFoundError(f"Initialization file not found: {file_path}")
    if file_path.suffix.lower() != ".csv":
        raise ValueError(f"Unsupported initialization file: {file_path}")
    data = pd.read_csv(file_path)
    return torch.as_tensor(data.to_numpy(copy=True), dtype=torch.float32).squeeze()


@Registry.register_helper("read_log_probs_from_file", "initialization")
def read_log_probs_from_file(shape, params):
    """Normalize vectors for sampling and convert matrix rows to log probabilities."""
    probabilities = read_float_from_file(shape, params)
    if probabilities.ndim not in (1, 2) or not torch.isfinite(probabilities).all():
        raise ValueError("Probabilities must be a finite vector or matrix")
    if (probabilities < 0).any():
        raise ValueError("Probabilities cannot be negative")

    if probabilities.ndim == 1:
        total = probabilities.sum()
        if total <= 0:
            raise ValueError("Probability vector must have positive mass")
        return probabilities / total

    row_sums = probabilities.sum(dim=-1, keepdim=True)
    if (row_sums <= 0).any():
        raise ValueError("Each probability row must have positive mass")
    probabilities = probabilities / row_sums
    return probabilities.clamp_min(1e-8).log()


@Registry.register_helper("custom_discrete_sampling_from_file", "initialization")
def custom_discrete_sampling_from_file(shape, params):
    probabilities = read_log_probs_from_file(None, params)
    if probabilities.ndim != 1:
        raise ValueError("Sampling probabilities must be a vector")

    output_shape = (shape,) if isinstance(shape, int) else tuple(shape)
    samples = torch.multinomial(
        probabilities,
        num_samples=math.prod(output_shape),
        replacement=True,
    )
    return samples.reshape(output_shape)


@Registry.register_helper("read_probability_logits_from_file", "initialization")
def read_probability_logits_from_file(shape, params):
    probabilities = read_log_probs_from_file(shape, params)
    if probabilities.ndim != 1:
        raise ValueError("Probability logits must be initialized from a vector")
    return probabilities.clamp_min(1e-8).log()


@Registry.register_helper("station_probs_from_file", "initialization")
def station_probs_from_file(shape, params):
    station_ids = read_from_file(shape, params).long().reshape(-1)
    num_users, num_stations = tuple(shape)
    if station_ids.numel() != num_users:
        raise ValueError(
            f"Expected {num_users} station ids, found {station_ids.numel()}"
        )
    if (station_ids < 0).any() or (station_ids >= num_stations).any():
        raise ValueError("Initial station id is outside the configured station range")
    return torch.nn.functional.one_hot(
        station_ids, num_classes=num_stations
    ).to(dtype=torch.float32)

@Registry.register_helper("random_station_probs", "initialization")
def random_station_probs(shape, params):
    station_ids = random_int(shape[0], {'lower_limit': 0, 'upper_limit': shape[1]}).long().reshape(-1)
    num_users, num_stations = tuple(shape)
    if station_ids.numel() != num_users:
        raise ValueError(f"Expected {num_users} station ids, found {station_ids.numel()}")
    if (station_ids < 0).any() or (station_ids >= num_stations).any():
            raise ValueError("Initial station id is outside the configured station range")
    return torch.nn.functional.one_hot(station_ids, num_classes=num_stations).to(dtype=torch.float32)


@Registry.register_helper("station_zero_probs", "initialization")
def station_zero_probs(shape, params):
    num_users, num_stations = tuple(shape)
    station_ids = torch.zeros(num_users, dtype=torch.long)
    return torch.nn.functional.one_hot(
        station_ids, num_classes=num_stations
    ).to(dtype=torch.float32)