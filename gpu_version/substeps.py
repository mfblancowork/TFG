import torch
from agent_torch.core import Registry
from agent_torch.core.substep import SubstepAction, SubstepTransition
from agent_torch.core.helpers import get_by_path
import re


def get_var(state, variable):
    return get_by_path(state, re.split("/", variable))


def _commute_work_probability(previous_commute_probs, houses, works):
    batch_size, num_stations = previous_commute_probs.shape
    origin_ids = torch.arange(
        num_stations, device=previous_commute_probs.device
    ).view(1, num_stations)
    commute_mass = previous_commute_probs.sum(dim=1, keepdim=True)
    previous_work_mass = previous_commute_probs.gather(
        1, works.reshape(batch_size, 1)
    )
    excluded_work_mass = (
        previous_work_mass
        * (origin_ids != houses[:, None])
        * (works != houses)[:, None]
    )
    work_destination = (origin_ids != works[:, None]) | (
        works == houses
    )[:, None]
    return (
        (commute_mass - excluded_work_mass).clamp_min(0.0)
        * work_destination
    )


def _travel_outputs(
    station_probs,
    type_weights,
    previous_commute_probs,
    houses,
    works,
    preferences,
    popularity,
    bikes,
    travel_counts,
    chunk_size=2048,
):
    num_users, num_stations = station_probs.shape
    dtype = type_weights.dtype
    station_probs = station_probs.to(dtype=dtype)
    previous_commute_probs = previous_commute_probs.to(dtype=dtype)
    preferences = preferences.to(dtype=dtype)
    popularity = popularity.reshape(-1).to(dtype=dtype)
    bikes = bikes.reshape(-1).to(dtype=dtype)
    travel_counts = travel_counts.to(dtype=dtype)

    commute_mass = previous_commute_probs.sum(dim=1)
    total_demand = (
        station_probs
        * (
            type_weights[:, 0]
            + type_weights[:, 1] * commute_mass
            + type_weights[:, 2]
        )[:, None]
    ).sum(dim=0)
    accepted_fraction = -torch.expm1(
        -bikes.clamp_min(0.0) / total_demand.clamp_min(1e-8)
    )

    next_station_parts = []
    next_commute_parts = []
    step_counts = torch.zeros_like(travel_counts)
    origin_ids = torch.arange(num_stations, device=station_probs.device)

    for start in range(0, num_users, chunk_size):
        end = min(start + chunk_size, num_users)
        station_chunk = station_probs[start:end]
        weights_chunk = type_weights[start:end]
        previous_chunk = previous_commute_probs[start:end]
        houses_chunk = houses[start:end].long()
        works_chunk = works[start:end].long()

        weighted_origins = station_chunk * accepted_fraction
        leisure_flows = weighted_origins * weights_chunk[:, 0, None]
        commute_flows = (
            weighted_origins
            * weights_chunk[:, 1, None]
            * commute_mass[start:end, None]
        )
        punctual_flows = weighted_origins * weights_chunk[:, 2, None]

        work_probability = _commute_work_probability(
            previous_chunk, houses_chunk, works_chunk
        )
        commute_to_work = (
            weighted_origins
            * weights_chunk[:, 1, None]
            * work_probability
        )
        commute_to_house = (
            weighted_origins
            * weights_chunk[:, 1, None]
            * (commute_mass[start:end, None] - work_probability)
        )

        commute_arrivals = torch.zeros_like(station_chunk)
        commute_arrivals.scatter_add_(
            1,
            works_chunk[:, None].expand(-1, num_stations),
            commute_to_work,
        )
        commute_arrivals.scatter_add_(
            1,
            houses_chunk[:, None].expand(-1, num_stations),
            commute_to_house,
        )

        punctual_distribution = torch.softmax(
            preferences[start:end] + popularity[None, :], dim=-1
        )
        punctual_arrivals = (
            punctual_distribution
            * punctual_flows.sum(dim=1, keepdim=True)
        )
        next_station_parts.append(
            station_chunk
            - commute_flows
            - punctual_flows
            + commute_arrivals
            + punctual_arrivals
        )
        next_commute_parts.append(
            previous_chunk
            * (1.0 - commute_arrivals.sum(dim=1, keepdim=True))
            + commute_arrivals
        )

        leisure_counts = leisure_flows.sum(dim=0)
        commute_count_values = torch.zeros(
            num_stations * num_stations,
            dtype=dtype,
            device=station_probs.device,
        )
        flat_origins = origin_ids.expand(end - start, -1) * num_stations
        commute_count_values.scatter_add_(
            0,
            (flat_origins + works_chunk[:, None]).reshape(-1),
            commute_to_work.reshape(-1),
        )
        commute_count_values.scatter_add_(
            0,
            (flat_origins + houses_chunk[:, None]).reshape(-1),
            commute_to_house.reshape(-1),
        )
        punctual_counts = punctual_flows.transpose(0, 1) @ punctual_distribution
        step_counts = step_counts + torch.stack(
            (
                torch.diag(leisure_counts),
                commute_count_values.reshape(num_stations, num_stations),
                punctual_counts,
            )
        )

    next_station_probs = torch.cat(next_station_parts, dim=0)
    next_commute_probs = torch.cat(next_commute_parts, dim=0)
    next_bikes = (
        bikes
        - step_counts.sum(dim=(0, 2))
        + step_counts.sum(dim=(0, 1))
    ).clamp_min(0.0)
    return (
        next_station_probs,
        next_bikes,
        next_commute_probs,
        travel_counts + step_counts,
    )


@Registry.register_substep("sample_users", "transition")
class SampleUsers(SubstepTransition):
    def forward(self, state, action):
        num_users = get_var(state, self.input_variables["n_users"]).to(
            dtype=torch.float32
        )
        num_travels = get_var(state, self.input_variables["n_travels"]).to(
            dtype=torch.float32
        )
        travelling = get_var(state, self.input_variables["travelling"])

        selection_probability = 1.0 - torch.pow(
            1.0 - num_users.reciprocal(), num_travels
        )
        expected_activity = torch.ones_like(
            travelling, dtype=torch.float32
        ) * selection_probability.reshape(())
        return {self.output_variables[0]: expected_activity}


@Registry.register_substep("choose_type_travel", "policy")
class ChooseTypeTravel(SubstepAction):
    def forward(self, state, observation):
        travelling = get_var(state, self.input_variables["travelling"])
        type_parameter_name = self.input_variables["type_logits"].replace(
            "/", "_"
        )
        age_parameter_name = self.input_variables["age_group_prob"].replace(
            "/", "_"
        )
        type_logits = state["parameters"][type_parameter_name]
        age_groups = get_var(state, self.input_variables["age_group"]).long()
        age_group_logits = state["parameters"][age_parameter_name]

        type_probabilities = torch.softmax(type_logits[age_groups], dim=-1)
        age_group_probabilities = torch.softmax(age_group_logits, dim=-1)
        age_group_counts = torch.bincount(
            age_groups,
            minlength=age_group_probabilities.numel(),
        ).to(dtype=age_group_probabilities.dtype)
        age_group_frequencies = age_group_counts / age_groups.numel()
        age_group_weights = age_group_probabilities / age_group_frequencies.clamp_min(
            torch.finfo(age_group_probabilities.dtype).eps
        )
        type_probabilities = (
            type_probabilities * age_group_weights[age_groups, None]
        )
        type_weights = travelling.to(dtype=type_probabilities.dtype)[:, None]
        return {
            self.output_variables[0]: type_weights * type_probabilities
        }


@Registry.register_substep("define_type", "transition")
class DefineType(SubstepTransition):
    def forward(self, state, action):
        type_weights = action["user"][self.output_variables[0]]
        return {self.output_variables[0]: type_weights}


@Registry.register_substep("choose_target", "policy")
class ChooseTarget(SubstepAction):
    def forward(self, state, observation):
        type_weights = get_var(state, self.input_variables["type_weights"])
        return {self.output_variables[0]: type_weights}


@Registry.register_substep("travel", "transition")
class Travel(SubstepTransition):
    def forward(self, state, action):
        type_weights = action["user"]["candidate_flows"]
        outputs = _travel_outputs(
            station_probs=get_var(
                state, self.input_variables["station_probs"]
            ),
            type_weights=type_weights,
            previous_commute_probs=get_var(
                state, self.input_variables["previous_commute_probs"]
            ),
            houses=get_var(state, "agents/user/house"),
            works=get_var(state, "agents/user/work"),
            preferences=get_var(
                state, "agents/user/station_preferences"
            ),
            popularity=get_var(state, "objects/station/popularity"),
            bikes=get_var(state, self.input_variables["bikes"]),
            travel_counts=get_var(
                state, self.input_variables["travel_counts"]
            ),
        )
        return dict(zip(self.output_variables, outputs))
