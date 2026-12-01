import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .base import Controller
from .dqn import QNetwork, ReplayBuffer, select_action, update_network


class DQNController(Controller):
    def __init__(self, spaces, algorithm):
        self.spaces = {str(agent): tuple(map(int, dims)) for agent, dims in spaces.items()}
        self.mode = algorithm.get("mode", "independent")
        self.hidden = tuple(map(int, algorithm.get("hidden_sizes", (64, 64))))
        self.device = torch.device(algorithm.get("device", "cpu"))
        self.gamma = float(algorithm.get("gamma", 0.99))
        self.batch_size = int(algorithm.get("batch_size", 64))
        self.train_every = int(algorithm.get("train_every", 4))
        self.target_sync = int(algorithm.get("target_update_freq", 500))
        self.epsilon = float(algorithm.get("epsilon_start", 1.0))
        self.epsilon_end = float(algorithm.get("epsilon_min", 0.05))
        self.epsilon_decay = float(algorithm.get("epsilon_decay", 0.9))
        if self.mode not in ("independent", "shared"):
            raise ValueError(f"Unsupported DQN mode: {self.mode}")
        if self.mode == "shared" and len(set(self.spaces.values())) != 1:
            raise ValueError("Shared DQN requires identical observation and action dimensions")
        if len(self.hidden) != 2 or any(width < 1 for width in self.hidden):
            raise ValueError("The original QNetwork requires exactly two hidden layers")
        if min(self.batch_size, self.train_every, self.target_sync) < 1:
            raise ValueError("DQN batch size and update frequencies must be positive")
        if not 0 <= self.epsilon_end <= self.epsilon <= 1:
            raise ValueError("Invalid DQN epsilon bounds")
        if not 0 < self.epsilon_decay <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("Invalid DQN epsilon decay or gamma")

        self.actor_key = {agent: "shared" if self.mode == "shared" else agent
                          for agent in self.spaces}
        self.online = {}
        self.target = {}
        self.optimizer = {}
        self.buffer = {}
        self.updates = {}
        self.losses = []
        self.steps = 0
        for agent, key in self.actor_key.items():
            if key in self.online:
                continue
            observations, actions = self.spaces[agent]
            self.online[key] = self._network(observations, actions)
            self.target[key] = self._network(observations, actions)
            self.target[key].load_state_dict(self.online[key].state_dict())
            self.optimizer[key] = torch.optim.Adam(
                self.online[key].parameters(), lr=float(algorithm.get("learning_rate", 0.0005)))
            self.buffer[key] = ReplayBuffer(algorithm.get("buffer_size", 20000))
            self.updates[key] = 0

    def _network(self, observations, actions):
        net = QNetwork(observations, actions)
        if self.hidden != (64, 64):
            net.fc1 = nn.Linear(observations, self.hidden[0])
            net.fc2 = nn.Linear(self.hidden[0], self.hidden[1])
            net.fc3 = nn.Linear(self.hidden[1], actions)
        return net.to(self.device)

    def act(self, agent_id, observation, explore=False):
        key = self.actor_key[agent_id]
        epsilon = self.epsilon if explore else 0.0
        return select_action(self.online[key], observation, epsilon,
                             self.spaces[agent_id][1], self.device)

    def observe(self, transitions):
        self.steps += 1
        for agent, (state, action, reward, next_state, done) in transitions.items():
            self.buffer[self.actor_key[agent]].add(
                np.asarray(state, dtype=np.float32), action, reward,
                np.asarray(next_state, dtype=np.float32), done)
        if self.steps % self.train_every:
            return
        for key in self.online:
            if len(self.buffer[key]) < self.batch_size:
                continue
            loss = update_network(self.online[key], self.target[key], self.buffer[key],
                                  self.optimizer[key], self.batch_size, self.gamma, self.device)
            self.losses.append({"step": self.steps, "policy": key, "loss": float(loss)})
            self.updates[key] += 1
            if self.updates[key] % self.target_sync == 0:
                self.target[key].load_state_dict(self.online[key].state_dict())

    def end_episode(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    @staticmethod
    def _convert_weights(weights, to_new):
        mapping = {"fc1": "network.0", "fc2": "network.2", "fc3": "network.4"}
        if to_new:
            return {key.replace(layer + ".", target + ".", 1): value
                    for key, value in weights.items()
                    for layer, target in mapping.items() if key.startswith(layer + ".")}
        reverse = {value: key for key, value in mapping.items()}
        if any(key.startswith("network.") for key in weights):
            return {key.replace(layer + ".", target + ".", 1): value
                    for key, value in weights.items()
                    for layer, target in reverse.items() if key.startswith(layer + ".")}
        return weights

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        weights = {key: self._convert_weights(net.state_dict(), to_new=True)
                   for key, net in self.online.items()}
        torch.save(weights, directory / "weights.pt")
        metadata = {"algorithm": "dqn", "mode": self.mode, "hidden_sizes": list(self.hidden),
                    "spaces": {key: list(value) for key, value in self.spaces.items()},
                    "trained_steps": self.steps}
        (directory / "model.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    def load(self, directory):
        directory = Path(directory)
        metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        if (metadata["algorithm"] != "dqn" or metadata["mode"] != self.mode
                or metadata["hidden_sizes"] != list(self.hidden)):
            raise ValueError("DQN checkpoint configuration mismatch")
        saved_spaces = {key: tuple(value) for key, value in metadata["spaces"].items()}
        if self.mode == "independent" and saved_spaces != self.spaces:
            raise ValueError("DQN checkpoint signal IDs or spaces mismatch")
        if self.mode == "shared" and set(saved_spaces.values()) != set(self.spaces.values()):
            raise ValueError("Shared DQN checkpoint space dimensions mismatch")
        weights = torch.load(directory / "weights.pt", map_location=self.device, weights_only=True)
        if weights.keys() != self.online.keys():
            raise ValueError("DQN checkpoint policies mismatch")
        for key, net in self.online.items():
            net.load_state_dict(self._convert_weights(weights[key], to_new=False))
            self.target[key].load_state_dict(net.state_dict())
            net.eval()
