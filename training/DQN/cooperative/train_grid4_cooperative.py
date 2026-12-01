"""Train four DQN agents from scratch for 40 episodes.
Alternate blocks of four normal and four high traffic episodes.
Each agent uses 50% local reward and 50% shared reward.
Intermediate checkpoints contain network weights only.
"""

from pathlib import Path
from traffic_experiments.evaluation.metrics import save_guard_diagnostics
from sumo_rl.environment.env import parallel_env
from sumo_rl.environment.observations import RedGuardObservationFunction
from algorithms.dqn import QNetwork, ReplayBuffer, select_action, update_network
import torch
import csv
import os

# Prevent an existing experiment from being overwritten.
os.makedirs("outputs/grid4/dqn_cooperative_mixed_120", exist_ok=False)
os.makedirs("outputs/grid4/dqn_cooperative_mixed_120/models")


device = torch.device("cpu")  # Run on CPU.

def vehicle_pedestrian_queue_reward(traffic_signal):
    """Penalize stopped vehicles and pedestrians at this intersection.

    Each stopped vehicle and each stopped pedestrian has weight 1.
    Divide by 100 to scale the reward. Count each user once per
    intersection, including only users already in the network.
    """
    vehicle_ids = set()
    pedestrian_edges = set()
    for lane in traffic_signal.lanes:
        if traffic_signal.lanes_type[lane] == "pedestrian":
            pedestrian_edges.add(traffic_signal.sumo.lane.getEdgeID(lane))
        else:
            vehicle_ids.update(traffic_signal.sumo.lane.getLastStepVehicleIDs(lane))

    pedestrian_ids = set()
    for edge in pedestrian_edges:
        pedestrian_ids.update(traffic_signal.sumo.edge.getLastStepPersonIDs(edge))

    stopped_vehicles = sum(
        0.0 <= traffic_signal.sumo.vehicle.getSpeed(vehicle) < 0.1
        for vehicle in vehicle_ids
    )
    stopped_pedestrians = sum(
        0.0 <= traffic_signal.sumo.person.getSpeed(person) < 0.1
        for person in pedestrian_ids
    )
    return -(stopped_vehicles + stopped_pedestrians) / 100.0


def create_env(scenario, episode):
    return parallel_env(
        net_file="sumo_rl/nets/grid4/grid4.net.xml",
        route_file=f"sumo_rl/nets/grid4/routes/traffic_{scenario}.rou.xml",
        out_csv_name=f"outputs/grid4/dqn_cooperative_mixed_120/simulations/episode_{episode + 1:03d}_{scenario}",
        sumo_seed="random",
        use_gui=False,
        single_agent=False,

        num_seconds=3600,
        delta_time=5,
        yellow_time=2,
        min_green=5,

        observation_class=RedGuardObservationFunction,
        reward_fn=vehicle_pedestrian_queue_reward,
        additional_sumo_cmd="--additional-files sumo_rl/nets/grid4/vtypes.xml --no-step-log true",
    )

agent_ids=["TL_NW","TL_NE","TL_SW","TL_SE"]  # The four controlled intersections.
agent_networks = {}  # Training components for each agent.

for agent_id in agent_ids:
    network = QNetwork(observations=58, actions=13).to(device)  # Independent online Q-network.
    target_network = QNetwork(observations=58, actions=13).to(device)  # Target network with the same architecture.
    target_network.load_state_dict(network.state_dict())  # Initialize the target from the online network.
    buffer = ReplayBuffer(buffer_size=20000)  # Replay capacity per agent.
    optimizer = torch.optim.Adam(network.parameters(), lr=0.0005)  # Optimizer for the online network.

    agent_networks[agent_id] = {
        "network": network,
        "target_network": target_network,
        "buffer": buffer,
        "optimizer": optimizer,
        "update_count": 0
    }

# Training settings
gamma = 0.99  # Discount factor.
epsilon = 1.0  # Initial exploration probability.
epsilon_min = 0.05  # Minimum exploration probability.
epsilon_decay = 0.90  # Epsilon reaches its minimum after about 29 episodes.
num_episodes = 120  # Total training episodes.
batch_size = 64  # Transitions sampled per update.
train_every = 4  # Update the online network every four environment steps.
target_update_freq = 500  # Synchronize after 500 online weight updates per agent.

rewards_history = []
loss_history = {agent_id: [] for agent_id in agent_ids}
step_count = 0


for episode in range(num_episodes):
    # Alternate traffic scenarios while retaining networks and replay buffers.
    scenario = "normal" if (episode // 4) % 2 == 0 else "high"
    env = create_env(scenario, episode)
    try:
        state, info = env.reset()
        # Enable the guard after reset recreates the TrafficSignal objects.
        for signal in env.unwrapped.env.traffic_signals.values():
            signal.configure_red_guard(max_red=120)
        # Refresh observations after enabling the service timers.
        state = {
            agent_id: env.unwrapped.env.traffic_signals[agent_id].compute_observation()
            for agent_id in env.agents
        }
        for observation in state.values():
            if observation.shape != (58,):
                raise ValueError("This experiment requires 58 observation features. Check observations.py.")

        episode_rewards = {agent_id: 0.0 for agent_id in agent_ids}  # Local returns for diagnostics.
        episode_shared_reward = 0.0


        while env.agents:

            actions = {}

            for agent_id in env.agents:

                network = agent_networks[agent_id]["network"]
                observations = state[agent_id]
                n_actions = env.action_space(agent_id).n

                action = select_action(network, observations, epsilon, n_actions, device)
                actions[agent_id] = action

            observations, rewards, terminateds, truncateds, infos = env.step(actions)
            step_count += 1
            # The same team reward is used by all four agents.
            shared_reward = sum(rewards[agent_id] for agent_id in agent_ids) / len(agent_ids)
            episode_shared_reward += shared_reward

            for agent_id in actions:
                mixed_reward = 0.5 * rewards[agent_id] + 0.5 * shared_reward
                episode_rewards[agent_id] += rewards[agent_id]
                buffer = agent_networks[agent_id]["buffer"]
                buffer.add(
                        state[agent_id],
                        actions[agent_id],
                        mixed_reward,
                        observations[agent_id],
                        terminateds[agent_id]
                )

                network = agent_networks[agent_id]["network"]
                target_network = agent_networks[agent_id]["target_network"]
                optimizer = agent_networks[agent_id]["optimizer"]

                if step_count % train_every == 0:
                    loss = update_network(network, target_network, buffer, optimizer, batch_size, gamma, device)

                    if loss is not None:
                        loss_history[agent_id].append(loss)
                        agent_networks[agent_id]["update_count"] += 1

                        if agent_networks[agent_id]["update_count"] % target_update_freq == 0:
                            target_network.load_state_dict(network.state_dict())

            state = observations

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_history.append({
            "shared_reward": episode_shared_reward,
            "local_rewards": episode_rewards.copy(),
        })
        # Save the simulation metrics before closing the environment.
        env.unwrapped.env.save_csv(
            f"outputs/grid4/dqn_cooperative_mixed_120/simulations/episode_{episode + 1:03d}_{scenario}",
            1,
        )
    finally:
        save_guard_diagnostics(env, Path(f"outputs/grid4/dqn_cooperative_mixed_120/simulations/episode_{episode + 1:03d}_{scenario}"))
        env.close()

    print(
        f"Episode {episode + 1}/{num_episodes} | scenario={scenario} | "
        f"epsilon={epsilon:.4f} | shared return={episode_shared_reward:.4f}",
        flush=True,
    )
    if (episode + 1) % 20 == 0:
        checkpoint_dir = f"outputs/grid4/dqn_cooperative_mixed_120/checkpoints/episode_{episode + 1}"
        os.makedirs(checkpoint_dir, exist_ok=True)
        for agent_id in agent_ids:
            torch.save(agent_networks[agent_id]["network"].state_dict(), f"{checkpoint_dir}/{agent_id}_dqn_model.pth")


# Save each agent’s final online network weights.
for agent_id in agent_ids:
    network = agent_networks[agent_id]["network"]
    torch.save(network.state_dict(),f"outputs/grid4/dqn_cooperative_mixed_120/models/{agent_id}_dqn_model.pth")

# Save the shared training return and the four local diagnostic returns.
with open("outputs/grid4/dqn_cooperative_mixed_120/rewards_history.csv", mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Episode", "Scenario", "Shared_Reward"] + agent_ids)

    for episode, rewards in enumerate(rewards_history, start=1):
        scenario = "normal" if ((episode - 1) // 4) % 2 == 0 else "high"
        row = [episode, scenario, rewards["shared_reward"]] + [
            rewards["local_rewards"][agent_id] for agent_id in agent_ids
        ]
        writer.writerow(row)

# Save the loss history for each agent.
with open("outputs/grid4/dqn_cooperative_mixed_120/loss_history.csv", mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Agent_ID", "Update_Count", "Loss"])

    for agent_id, losses in loss_history.items():
        for update_count, loss in enumerate(losses, start=1):
            writer.writerow([agent_id, update_count, loss])
