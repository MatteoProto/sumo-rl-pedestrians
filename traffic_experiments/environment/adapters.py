"""Adapt PettingZoo observation/action spaces to algorithm-neutral dimensions."""
from __future__ import annotations

def spaces_from_env(env) -> dict[str, tuple[int, int]]:
    result = {}
    for agent in env.possible_agents:
        obs_space = env.observation_space(agent)
        action_space = env.action_space(agent)
        if len(obs_space.shape) != 1 or not hasattr(action_space, "n"):
            raise ValueError(f"Algorithm expects flat observations and discrete actions, got {agent}")
        result[agent] = (int(obs_space.shape[0]), int(action_space.n))
    return result


