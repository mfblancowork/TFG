import torch
import torch.nn.functional as F
from agent_torch.core import Registry
from agent_torch.core.substep import SubstepAction, SubstepTransition
from agent_torch.core.helpers import get_by_path
import re


def get_var(state, variable):
    return get_by_path(state, re.split("/", variable))


def _route_probabilities(
    station_probs,
    previous_commute_probs,
    preferences,
    houses,
    works,
    popularity,
):
    num_users, num_stations = station_probs.shape
    device = station_probs.device
    station_ids = torch.arange(num_stations, device=device)
    origin_ids = station_ids.view(1, 1, num_stations)
    previous_ids = station_ids.view(1, num_stations, 1)

    house_ids = houses.reshape(num_users, 1, 1)
    work_ids = works.reshape(num_users, 1, 1)
    previous_is_house = previous_ids == house_ids
    previous_is_work = previous_ids == work_ids
    origin_is_house = origin_ids == house_ids
    origin_is_work = origin_ids == work_ids

    commute_to_work = previous_is_house & ~origin_is_work
    commute_to_house = (
        ~commute_to_work & previous_is_work & ~origin_is_house
    )
    commute_to_work = commute_to_work | (
        ~commute_to_work & ~commute_to_house & ~origin_is_work
    )
    commute_targets = torch.where(commute_to_work, work_ids, house_ids)
    commute_targets = commute_targets.expand(-1, num_stations, -1)
    commute_one_hot = F.one_hot(
        commute_targets, num_classes=num_stations
    ).to(dtype=station_probs.dtype)
    commute_routes = torch.einsum(
        "up,upod->uod", previous_commute_probs, commute_one_hot
    )

    leisure_routes = torch.eye(
        num_stations, dtype=station_probs.dtype, device=device
    ).expand(num_users, -1, -1)
    punctual_distribution = torch.softmax(
        preferences + popularity.reshape(1, num_stations), dim=-1
    )
    punctual_routes = punctual_distribution[:, None, :].expand(
        -1, num_stations, -1
    )

    return torch.stack(
        (leisure_routes, commute_routes, punctual_routes), dim=1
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
        type_logits = state["parameters"][type_parameter_name]
        age_groups = get_var(state, self.input_variables["age_group"]).long()

        type_probabilities = torch.softmax(type_logits[age_groups], dim=-1)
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
        station_probs = get_var(state, self.input_variables["station_probs"])
        previous_commute_probs = get_var(
            state, self.input_variables["previous_commute_probs"]
        )
        preferences = get_var(
            state, self.input_variables["station_prefs"]
        ).to(dtype=station_probs.dtype)
        houses = get_var(state, self.input_variables["house"]).long()
        works = get_var(state, self.input_variables["work"]).long()
        popularity = get_var(
            state, self.input_variables["station_pop"]
        ).to(dtype=station_probs.dtype)

        routes = _route_probabilities(
            station_probs,
            previous_commute_probs,
            preferences,
            houses,
            works,
            popularity,
        )
        candidate_flows = (
            type_weights[:, :, None, None]
            * station_probs[:, None, :, None]
            * routes
        )
        return {self.output_variables[0]: candidate_flows}


@Registry.register_substep("travel", "transition")
class Travel(SubstepTransition):
    def forward(self, state, action):
        candidate_flows = action["user"]["candidate_flows"]
        station_probs = get_var(
            state, self.input_variables["station_probs"]
        ).to(dtype=candidate_flows.dtype)
        bikes = get_var(state, self.input_variables["bikes"]).reshape(-1).to(
            dtype=candidate_flows.dtype
        )
        previous_commute_probs = get_var(
            state, self.input_variables["previous_commute_probs"]
        ).to(dtype=candidate_flows.dtype)
        travel_counts = get_var(
            state, self.input_variables["travel_counts"]
        ).to(dtype=candidate_flows.dtype)

        demand_by_origin = candidate_flows.sum(dim=(0, 1, 3))
        accepted_fraction = -torch.expm1(
            -bikes.clamp_min(0.0) / demand_by_origin.clamp_min(1e-8)
        )
        accepted_flows = candidate_flows * accepted_fraction[
            None, None, :, None
        ]
        step_counts = accepted_flows.sum(dim=0)

        departures_by_user = accepted_flows.sum(dim=(1, 3))
        arrivals_by_user = accepted_flows.sum(dim=(1, 2))
        next_station_probs = station_probs - departures_by_user + arrivals_by_user

        commute_arrivals = accepted_flows[:, 1].sum(dim=1)
        commute_mass = commute_arrivals.sum(dim=1, keepdim=True)
        next_commute_probs = (
            previous_commute_probs * (1.0 - commute_mass) + commute_arrivals
        )

        departures = step_counts.sum(dim=(0, 2))
        arrivals = step_counts.sum(dim=(0, 1))
        next_bikes = (bikes - departures + arrivals).clamp_min(0.0)
        next_counts = travel_counts + step_counts

        outputs = (
            next_station_probs,
            next_bikes,
            next_commute_probs,
            next_counts,
        )
        return dict(zip(self.output_variables, outputs))
