import numpy as np
import torch

from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, observations, actions, hidden_sizes=(64, 64)):
        super().__init__()
        layers = []
        previous = observations
        for width in hidden_sizes:
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            previous = width
        self.features = nn.Sequential(*layers)
        self.actor = nn.Linear(previous, actions)
        self.critic = nn.Linear(previous, 1)

    def forward(self, x):
        features = self.features(x)
        return self.actor(features), self.critic(features).squeeze(-1)


def select_action(network, observation, explore, device):
    with torch.no_grad():
        state = torch.as_tensor(observation, dtype=torch.float32, device=device)
        logits, _ = network(state)
        if explore:
            return int(Categorical(logits=logits).sample().item())
        return int(logits.argmax().item())


def update_network(network, optimizer, trajectories, gamma, entropy_coef, value_coef, max_grad_norm, device):
    states, actions, returns = [], [], []
    for trajectory in trajectories:
        with torch.no_grad():
            last = trajectory[-1]
            value = 0.0 if last[4] else float(network(torch.as_tensor(
                last[3], dtype=torch.float32, device=device))[1].item())
        discounted = []
        for state, action, reward, next_state, done in reversed(trajectory):
            value = reward + gamma * value * (1.0 - float(done))
            discounted.append(value)

        states.extend(item[0] for item in trajectory)
        actions.extend(item[1] for item in trajectory)
        returns.extend(reversed(discounted))

    x = torch.as_tensor(np.stack(states), dtype=torch.float32, device=device)
    a = torch.as_tensor(actions, dtype=torch.int64, device=device)
    target = torch.as_tensor(returns, dtype=torch.float32, device=device)

    logits, values = network(x)
    policy = Categorical(logits=logits)
    advantage = target - values

    loss = -(policy.log_prob(a) * advantage.detach()).mean()
    loss += value_coef * advantage.square().mean()
    loss -= entropy_coef * policy.entropy().mean()

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(network.parameters(), max_grad_norm)
    optimizer.step()

    return float(loss.item())