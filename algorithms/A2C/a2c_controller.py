import json
from pathlib import Path

import numpy as np
import torch

from ..base import Controller
from .a2c import ActorCritic, select_action, update_network


class A2CController(Controller):
    def __init__(self, spaces, algorithm):
        self.spaces = {agent: tuple(map(int, dims)) for agent, dims in spaces.items()}
        self.mode = algorithm.get("mode", "independent")
        self.shared_reward_weight = float(algorithm.get("shared_reward_weight", 0.0))

        if not 0.0 <= self.shared_reward_weight <= 1.0:
            raise ValueError("shared_reward_weight deve essere tra 0 e 1")
        self.hidden = tuple(algorithm.get("hidden_sizes", (64, 64)))
        self.device = torch.device(algorithm.get("device", "cpu"))
        self.gamma = float(algorithm.get("gamma", 0.99))
        self.n_steps = int(algorithm.get("n_steps", 5))
        self.entropy_coef = float(algorithm.get("entropy_coef", 0.01))
        self.value_coef = float(algorithm.get("value_coef", 0.5))
        self.max_grad_norm = float(algorithm.get("max_grad_norm", 0.5))
        if self.mode not in ("independent", "shared"):
            raise ValueError("Unsupported A2C mode")
        if self.mode == "shared" and len(set(self.spaces.values())) != 1:
            raise ValueError("Shared A2C requires identical observation and action dimensions")
        if self.n_steps < 1 or not 0 <= self.gamma <= 1:
            raise ValueError("Invalid A2C n_steps or gamma")
        self.actor_key = {agent: "shared" if self.mode == "shared" else agent
                          for agent in self.spaces}
        self.networks = {}
        self.optimizers = {}
        self.rollouts = {agent: [] for agent in self.spaces}
        self.losses = []
        self.steps = 0
        for agent, key in self.actor_key.items():
            if key not in self.networks:
                observations, actions = self.spaces[agent]
                network = ActorCritic(observations, actions, self.hidden).to(self.device)
                self.networks[key] = network
                self.optimizers[key] = torch.optim.Adam(
                    network.parameters(), lr=float(algorithm.get("learning_rate", 0.0007)))

    def act(self, agent_id, observation, explore=False):
        network = self.networks[self.actor_key[agent_id]]
        return select_action(network, observation, explore, self.device)

    def observe(self, transitions):
        if not transitions:
            return

        weight = self.shared_reward_weight

        if weight and transitions.keys() != self.spaces.keys():
            raise ValueError("Shared reward richiede tutti gli agenti")

        shared_reward = (
            sum(item[2] for item in transitions.values()) / len(transitions)
            if weight else 0.0
        )
        self.steps += 1
        for agent, (state, action, reward, next_state, done) in transitions.items():
            self.rollouts[agent].append((np.asarray(state, dtype=np.float32).copy(),
                                        int(action), float((1 - weight) * reward + weight * shared_reward),
                                        np.asarray(next_state, dtype=np.float32).copy(), bool(done)))
        if self.steps % self.n_steps == 0 or any(item[4] for item in transitions.values()):
            self._learn()

    def _learn(self):
        groups = {}
        for agent, rollout in self.rollouts.items():
            if rollout:
                groups.setdefault(self.actor_key[agent], []).append(rollout)
                self.rollouts[agent] = []
        for key, trajectories in groups.items():
            loss = update_network(
                self.networks[key], self.optimizers[key], trajectories,
                self.gamma, self.entropy_coef, self.value_coef,
                self.max_grad_norm, self.device)
            self.losses.append({"step": self.steps, "policy": key, "loss": loss})

    def end_episode(self):
        self._learn()

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({key: network.state_dict() for key, network in self.networks.items()},
                   directory / "weights.pt")
        (directory / "model.json").write_text(json.dumps({
            "algorithm": "a2c", "mode": self.mode, "hidden_sizes": list(self.hidden),
            "spaces": {agent: list(dims) for agent, dims in self.spaces.items()},
        }, indent=2) + "\n", encoding="utf-8")

    def load(self, directory):
        directory = Path(directory)
        meta = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        if (meta["algorithm"] != "a2c" or meta["mode"] != self.mode
                or meta["hidden_sizes"] != list(self.hidden)):
            raise ValueError("A2C checkpoint configuration mismatch")
        saved_spaces = {agent: tuple(dims) for agent, dims in meta["spaces"].items()}
        if (self.mode == "independent" and saved_spaces != self.spaces) or (
                self.mode == "shared" and set(saved_spaces.values()) != set(self.spaces.values())):
            raise ValueError("A2C checkpoint observation/action dimensions mismatch")
        weights = torch.load(directory / "weights.pt", map_location=self.device, weights_only=True)
        if weights.keys() != self.networks.keys():
            raise ValueError("A2C checkpoint policies mismatch")
        for key, network in self.networks.items():
            network.load_state_dict(weights[key])
            network.eval()

