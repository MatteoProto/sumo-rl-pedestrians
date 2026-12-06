import torch 
import random

from torch import nn
from collections import deque 

# DQN Q-network: two hidden layers of 64 neurons with ReLU
# and a final layer that produces a Q-value for each action.
class QNetwork(nn.Module):

    def __init__(self, observations, actions):
        super(QNetwork, self).__init__()

        self.fc1 = nn.Linear(observations,64)
        self.fc2 = nn.Linear(64,64)
        self.fc3 = nn.Linear(64,actions)
        self.relu= nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x

# Function to select an action according to the epsilon-greedy policy:
# 1. with probability epsilon, it selects a random action
# 2. with probability 1-epsilon, it selects the action with the highest Q-value.
def select_action(network,observation,epsilon,n_actions,device):

    if torch.rand(1).item() < epsilon:
        return torch.randint(0,n_actions,(1,)).item()

    else:
        with torch.no_grad():
            return network(torch.as_tensor(observation,dtype=torch.float32).to(device)).argmax().item()


# ReplayBuffer stores the agent's past experiences for reuse.
# During training, it samples random batches, reducing the correlation
# between consecutive experiences and promoting learning stability.
class ReplayBuffer:

    # Function to initialize the replay buffer with a specified maximum size.
    def __init__(self,buffer_size):
        self.memory = deque(maxlen = buffer_size)

    # Function to add an experience to the replay buffer.
    def add(self, observation, action, reward, next_observation, terminated):
        self.memory.append((observation.copy(), action, reward, next_observation.copy(), terminated))

    # Function to sample a batch of experiences from the replay buffer.
    # Returns a batch of tuples (observation, action, reward, next observation, terminated).
    def sample(self,batch_size):
        return random.sample(list(self.memory), batch_size)

    # Function to obtain the length of the replay buffer.
    def __len__(self):
        return len(self.memory)


def update_network(network, target_network, buffer, optimizer, batch_size, gamma, device):

    if len(buffer) < batch_size:
        return

    # Samples a batch of experiences from the replay buffer
    batch = buffer.sample(batch_size)

    # Extracts the components of the batch
    observation, actions, rewards, next_observations, terminateds = zip(*batch)

    # Converts the batch components into PyTorch tensors and moves them to the specified device (CPU or GPU).
    observation = torch.as_tensor(observation, dtype=torch.float32).to(device)
    actions = torch.as_tensor(actions, dtype=torch.int64).unsqueeze(-1).to(device)
    rewards = torch.as_tensor(rewards, dtype=torch.float32).unsqueeze(-1).to(device)
    next_observations = torch.as_tensor(next_observations, dtype=torch.float32).to(device)
    terminateds = torch.as_tensor(terminateds, dtype=torch.float32).unsqueeze(-1).to(device)

    # Computes the current Q-values for the selected actions
    q_values = network(observation).gather(1,actions)

    # Computes the target Q-values for the next observations using the target network
    with torch.no_grad():
        next_q_values = target_network(next_observations).max(1)[0].unsqueeze(-1)
        target_q_values = rewards + (gamma * next_q_values * (1-terminateds))

    loss = nn.functional.mse_loss(q_values, target_q_values)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()