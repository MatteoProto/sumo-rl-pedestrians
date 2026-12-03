import json
import numpy as np
import torch

from pathlib import Path
from torch import nn
from ..base import Controller
from .dqn import QNetwork, ReplayBuffer, select_action, update_network


class DQNController(Controller):
    
    def __init__(self, spaces, algorithm):

        self.spaces = {str(agent): tuple(map(int, dims)) for agent, dims in spaces.items()}
        self.mode = algorithm.get("mode", "independent") # "mode" controls parameter sharing; reward sharing is configured separately.
        self.shared_reward_weight = float(algorithm.get("shared_reward_weight", 0.0))
        
        if not 0.0 <= self.shared_reward_weight <= 1.0:
            raise ValueError("DQN shared_reward_weight must be between 0 and 1")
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
        
        if not transitions:
            return
        weight = self.shared_reward_weight
        shared_reward = 0.0
        
        if weight > 0.0:
            # Require all agents so that the team average has a consistent scope.
            if transitions.keys() != self.spaces.keys():
                raise ValueError("Shared reward requires transitions for every controlled agent")
            shared_reward = sum(item[2] for item in transitions.values()) / len(transitions)
        self.steps += 1
        
        for agent, (state, action, reward, next_state, done) in transitions.items():
            training_reward = ((1.0 - weight) * reward + weight * shared_reward
                               if weight > 0.0 else reward)
            self.buffer[self.actor_key[agent]].add(
                np.asarray(state, dtype=np.float32), action, training_reward,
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
        metadata = {"algorithm": "dqn", "mode": self.mode,
                    "shared_reward_weight": self.shared_reward_weight,
                    "hidden_sizes": list(self.hidden),
                    "spaces": {key: list(value) for key, value in self.spaces.items()},
                    "trained_steps": self.steps}
        (directory / "model.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    def load(self, directory):
        directory = Path(directory)
        metadata_file = directory / "model.json"
        weights_file = directory / "weights.pt"
        
        if not metadata_file.exists() and not weights_file.exists():
            self._load_legacy(directory)
            return
        
        if not metadata_file.is_file() or not weights_file.is_file():
            raise FileNotFoundError("Incomplete DQN checkpoint: model.json and weights.pt are both required")
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        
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

    def _load_legacy(self, directory):
        """Load the original per-agent .pth files for evaluation, without conversion.
        Observation semantics and environment settings must be supplied separately.
        Tensor dimensions alone cannot identify the original training configuration.
        """
        if self.mode != "independent":
            raise ValueError("Legacy per-agent DQN files require mode='independent' (separate networks)")
        paths = {agent: directory / f"{agent}_dqn_model.pth" for agent in self.spaces}
        missing = [str(path) for path in paths.values() if not path.is_file()]
        
        if missing:
            raise FileNotFoundError("Missing legacy DQN files: " + ", ".join(missing))
        weights = {}
        # Validate all agents before changing any network parameters.
        
        for agent, path in paths.items():
            loaded = torch.load(path, map_location=self.device, weights_only=True)
            expected = self.online[agent].state_dict()
            
            if not isinstance(loaded, dict) or loaded.keys() != expected.keys():
                raise ValueError(f"Legacy DQN parameter names do not match for {agent}: {path}")
            
            if any(not isinstance(loaded[key], torch.Tensor)
                   or loaded[key].shape != expected[key].shape for key in expected):
                raise ValueError(f"Legacy DQN dimensions do not match for {agent}: {path}")
            weights[agent] = loaded
        
        for agent, loaded in weights.items():
            self.online[agent].load_state_dict(loaded)
            self.target[agent].load_state_dict(loaded)
            self.online[agent].eval()