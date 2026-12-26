from tqdm import trange

from agent_torch.core import Runner


class MemoryRunner(Runner):
    """AgentTorch runner that avoids copying unused per-substep snapshots."""

    def step(
        self,
        num_steps: int | None = None,
        progress_description: str | None = None,
    ) -> None:
        if self.state is None:
            raise RuntimeError("The runner must be initialized before stepping")
        if not num_steps:
            num_steps = self.config["simulation_metadata"][
                "num_steps_per_episode"
            ]

        steps = (
            trange(num_steps, desc=progress_description)
            if progress_description
            else range(num_steps)
        )
        for time_step in steps:
            self.state["current_step"] = time_step

            for substep in self.config["substeps"].keys():
                observation_profile = {}
                action_profile = {}

                for agent_type in self.config["substeps"][substep][
                    "active_agents"
                ]:
                    if substep != self.state["current_substep"]:
                        raise RuntimeError(
                            f"Expected substep {substep}, got "
                            f"{self.state['current_substep']}"
                        )

                    observation_profile[agent_type] = self.controller.observe(
                        self.state,
                        self.initializer.observation_function,
                        agent_type,
                    )
                    action_profile[agent_type] = self.controller.act(
                        self.state,
                        observation_profile[agent_type],
                        self.initializer.policy_function,
                        agent_type,
                    )

                self.state = self.controller.progress(
                    self.state,
                    action_profile,
                    self.initializer.transition_function,
                )
