from sumo_rl.environment.env import parallel_env
from sumo_rl.environment.observations import RedGuardObservationFunction
from sumo_rl.environment.traffic_signal import TrafficSignal
from training.DQN.independent.dqn import QNetwork, select_action
import torch
import csv
import os
import json
from evaluate.events.road_events import create_event, attach_event_diversions

DIAGNOSTIC_FIELDS = [
    "time_s", "decision", "requested_action", "phase_before", "phase_after",
    "signal_before", "signal_after", "requested_signal", "lane_id", "edge_id",
    "user_type", "count_scope", "signal_indices", "lane_signal_before",
    "lane_signal_after", "lane_requested_signal", "users", "stopped",
    "current_wait_sum_s", "current_wait_max_s", "vehicle_accumulated_wait_sum_s",
]


def diagnostic_lane_links(traffic_signal):
    mapping = {lane: set() for lane in traffic_signal.lanes}
    links = traffic_signal.sumo.trafficlight.getControlledLinks(traffic_signal.id)
    for index, group in enumerate(links):
        for link in group or ():
            if link[0] in mapping:
                mapping[link[0]].add(index)
    return {lane: sorted(indices) for lane, indices in mapping.items()}


def write_tlse_snapshot(writer, traffic_signal, lane_links, decision, action,
                        phase_before, signal_before):
    """Legge soltanto TraCI: non modifica semafori, reward o stato del DQN.

    Gli utenti sono contati alla fine dell'intervallo di decisione (5 s).
    Per i pedoni l'ambito è la strada/area pedonale, non la singola corsia.
    current_wait usa getWaitingTime per entrambi; la colonna accumulata
    è separata e riguarda solo i veicoli presenti nella corsia.
    """
    sumo = traffic_signal.sumo
    signal_after = sumo.trafficlight.getRedYellowGreenState(traffic_signal.id)
    phase_after = sumo.trafficlight.getPhase(traffic_signal.id)
    requested = "" if action is None else traffic_signal.green_phases[action].state
    # Cache per evitare di contare o interrogare due volte la stessa area pedonale.
    pedestrian_cache = {}
    for lane in traffic_signal.lanes:
        edge = sumo.lane.getEdgeID(lane)
        pedestrian = traffic_signal.lanes_type[lane] == "pedestrian"
        if pedestrian:
            if edge not in pedestrian_cache:
                ids = set(sumo.edge.getLastStepPersonIDs(edge))
                speeds = {p: sumo.person.getSpeed(p) for p in ids}
                valid = [p for p in ids if speeds[p] >= 0]
                waits = [sumo.person.getWaitingTime(p) for p in valid]
                stopped = sum(speeds[p] < 0.1 for p in valid)
                pedestrian_cache[edge] = (len(valid), stopped, waits)
            count, stopped, waits = pedestrian_cache[edge]
            accumulated = ""
        else:
            ids = set(sumo.lane.getLastStepVehicleIDs(lane))
            count = len(ids)
            stopped = sumo.lane.getLastStepHaltingNumber(lane)
            waits = [sumo.vehicle.getWaitingTime(v) for v in ids]
            accumulated = sum(sumo.vehicle.getAccumulatedWaitingTime(v) for v in ids)
        indices = lane_links[lane]
        def lane_signal(signal):
            return "".join(signal[i] for i in indices) if signal else ""
        writer.writerow(dict(
            time_s=sumo.simulation.getTime(), decision=decision,
            requested_action="" if action is None else action,
            phase_before=phase_before, phase_after=phase_after,
            signal_before=signal_before, signal_after=signal_after,
            requested_signal=requested, lane_id=lane, edge_id=edge,
            user_type="pedestrian" if pedestrian else "vehicle",
            count_scope="edge" if pedestrian else "lane",
            signal_indices=";".join(map(str, indices)),
            lane_signal_before=lane_signal(signal_before),
            lane_signal_after=lane_signal(signal_after),
            lane_requested_signal=lane_signal(requested),
            users=count, stopped=stopped, current_wait_sum_s=sum(waits),
            current_wait_max_s=max(waits, default=0.0),
            vehicle_accumulated_wait_sum_s=accumulated,
        ))


SW_CONTEXT_FIELDS = [
    "time_s", "actual_signal", "all_red", "target_phase", "is_transition",
    "time_since_phase_change_s", "last_requested_action", "guard_selected_action",
    "guard_plan", "service_start_s", "movement_service_gaps_s",
    "blocked_crossings", "crossing_users",
]
OUTGOING_FIELDS = [
    "time_s", "decision", "lane_id", "length_m", "vehicles", "stopped", "density",
]


def write_sw_context(writer, traffic_signal):
    """Read guard state after its normal update, without changing control."""
    ts = traffic_signal
    now = float(ts.env.sim_step)
    signal = ts.sumo.trafficlight.getRedYellowGreenState(ts.id)
    crossings = sorted({edge for edges in ts._guard_ped_crossings.values() for edge in edges})
    crossing_users = {}
    for edge in crossings:
        crossing_users[edge] = [
            {"id": person, "speed_m_s": ts.sumo.person.getSpeed(person),
             "waiting_time_s": ts.sumo.person.getWaitingTime(person)}
            for person in sorted(set(ts.sumo.edge.getLastStepPersonIDs(edge)))
        ]
    writer.writerow(dict(
        time_s=now, actual_signal=signal,
        all_red=bool(signal) and all(c == "r" for c in signal),
        target_phase=ts.green_phase, is_transition=ts.is_yellow,
        time_since_phase_change_s=ts.time_since_last_phase_change,
        last_requested_action=ts.guard_last_requested_action,
        # This is a selected target, not proof that it is physically active.
        guard_selected_action=ts.guard_last_applied_action,
        guard_plan=json.dumps(list(ts._guard_plan)),
        service_start_s=ts._guard_service_start,
        movement_service_gaps_s=json.dumps({
            str(i): now - since for i, since in sorted(ts._guard_since.items())
        }),
        blocked_crossings=json.dumps(sorted(ts._guard_blocked_crossings)),
        crossing_users=json.dumps(crossing_users),
    ))


def attach_sw_trace(traffic_signal, writer):
    """Preserve the original update and append read-only logging each second."""
    original_update = traffic_signal.update

    def update_with_trace():
        original_update()
        write_sw_context(writer, traffic_signal)

    traffic_signal.update = update_with_trace
    return original_update


def write_outgoing_snapshot(writer, traffic_signal, decision):
    ts = traffic_signal
    for lane in sorted(set(ts.out_lanes)):
        if ts.out_lanes_type[lane] != "vehicle":
            continue
        writer.writerow(dict(
            time_s=float(ts.env.sim_step), decision=decision, lane_id=lane,
            length_m=ts.lanes_length[lane],
            vehicles=len(ts.sumo.lane.getLastStepVehicleIDs(lane)),
            stopped=ts.sumo.lane.getLastStepHaltingNumber(lane),
            density=min(1.0, max(0.0, ts.get_lane_density(lane))),
        ))


if not hasattr(TrafficSignal, "configure_red_guard"):
    raise RuntimeError(
        "Aggiorna sumo_rl/environment/traffic_signal.py con la versione red120; "
        "la copia originale puo restare in traffic_signal_test.py."
    )

device = torch.device("cpu")

seed = 42
scenario = "normal"
event_seed = 0
use_events = True  # Activate only for evaluations with road events.

models_dir = "outputs/grid4/dqn_independent_final/models"
output_root = "outputs/grid4/dqn_independent_final"
if use_events:
    output_dir = f"{output_root}/evaluation_{scenario}_events/seed{seed}_event{event_seed}"
else:
    output_dir = f"{output_root}/evaluation_{scenario}/seed{seed}"
os.makedirs(output_dir, exist_ok=True)

event_file = None
additional_sumo_cmd = (
    "--additional-files sumo_rl/nets/grid4/vtypes.xml --no-step-log true"
)
if use_events:
    event_file = create_event(output_dir=output_dir, seed=event_seed)
    additional_sumo_cmd = (
        f"--additional-files sumo_rl/nets/grid4/vtypes.xml,{event_file} "
        f"--stop-output {output_dir}/event_stops.xml "
        "--device.rerouting.mode 8 "
        "--no-step-log true"
    )

# Inizializzazione dell'ambiente SUMO-RL
env = parallel_env(
    net_file="sumo_rl/nets/grid4/grid4.net.xml",
    route_file=f"sumo_rl/nets/grid4/routes/traffic_{scenario}.rou.xml",
    out_csv_name=f"{output_dir}/dqn_evaluation",

    use_gui=False,
    sumo_seed=seed,
    single_agent=False,

    num_seconds=3600,
    delta_time=5,
    yellow_time=2,
    min_green=5,

    observation_class=RedGuardObservationFunction,
    reward_fn="diff-waiting-time",
    additional_sumo_cmd=additional_sumo_cmd,
)


# Caricamento delle reti DQN addestrate
agent_ids = ["TL_NW", "TL_NE", "TL_SW", "TL_SE"]
agent_networks = {}

for agent_id in agent_ids:

    network = QNetwork(observations=58, actions=13).to(device)

    model_path = f"{models_dir}/{agent_id}_dqn_model.pth"

    network.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )

    network.eval()

    agent_networks[agent_id] = network


# Durante la valutazione non utilizziamo esplorazione casuale
epsilon = 0.0
episode_rewards = {agent_id: 0.0 for agent_id in agent_ids}
step_count = 0
diagnostic_file = open(f"{output_dir}/TL_SE_diagnostic.csv", "w", newline="")
diagnostic_writer = csv.DictWriter(diagnostic_file, fieldnames=DIAGNOSTIC_FIELDS)
diagnostic_writer.writeheader()
sw_diagnostic_file = open(f"{output_dir}/TL_SW_diagnostic.csv", "w", newline="")
sw_diagnostic_writer = csv.DictWriter(sw_diagnostic_file, fieldnames=DIAGNOSTIC_FIELDS)
sw_diagnostic_writer.writeheader()
sw_context_file = open(f"{output_dir}/TL_SW_context.csv", "w", newline="")
sw_context_writer = csv.DictWriter(sw_context_file, fieldnames=SW_CONTEXT_FIELDS)
sw_context_writer.writeheader()
sw_outgoing_file = open(f"{output_dir}/TL_SW_outgoing.csv", "w", newline="")
sw_outgoing_writer = csv.DictWriter(sw_outgoing_file, fieldnames=OUTGOING_FIELDS)
sw_outgoing_writer.writeheader()
sw_original_update = None
stop_event_diversions = None

try:
    # Inizio della simulazione
    state, info = env.reset()
    if use_events:
        stop_event_diversions = attach_event_diversions(
            env.unwrapped.env, event_file
        )
    for signal in env.unwrapped.env.traffic_signals.values():
        signal.configure_red_guard(max_red=120)
    state = {
        agent_id: env.unwrapped.env.traffic_signals[agent_id].compute_observation()
        for agent_id in env.agents
    }
    for observation in state.values():
        if observation.shape != (58,):
            raise ValueError("La prova con timer richiede 58 osservazioni: controlla observations.py.")
    traffic_signal = env.unwrapped.env.traffic_signals["TL_SE"]
    lane_links = diagnostic_lane_links(traffic_signal)
    initial_signal = traffic_signal.sumo.trafficlight.getRedYellowGreenState("TL_SE")
    initial_phase = traffic_signal.sumo.trafficlight.getPhase("TL_SE")
    write_tlse_snapshot(diagnostic_writer, traffic_signal, lane_links, 0, None, initial_phase, initial_signal)
    diagnostic_file.flush()
    sw_signal = env.unwrapped.env.traffic_signals["TL_SW"]
    sw_lane_links = diagnostic_lane_links(sw_signal)
    sw_initial_signal = sw_signal.sumo.trafficlight.getRedYellowGreenState("TL_SW")
    sw_initial_phase = sw_signal.sumo.trafficlight.getPhase("TL_SW")
    write_tlse_snapshot(sw_diagnostic_writer, sw_signal, sw_lane_links, 0, None,
                        sw_initial_phase, sw_initial_signal)
    write_outgoing_snapshot(sw_outgoing_writer, sw_signal, 0)
    write_sw_context(sw_context_writer, sw_signal)
    sw_original_update = attach_sw_trace(sw_signal, sw_context_writer)

    while env.agents:

        actions = {}

        # Ogni semaforo seleziona l'azione migliore secondo la propria rete
        for agent_id in env.agents:

            network = agent_networks[agent_id]
            observation = state[agent_id]
            n_actions = env.action_space(agent_id).n

            action = select_action(
                network, observation, epsilon, n_actions, device
            )

            actions[agent_id] = action

        phase_before = traffic_signal.sumo.trafficlight.getPhase("TL_SE")
        signal_before = traffic_signal.sumo.trafficlight.getRedYellowGreenState("TL_SE")

        sw_phase_before = sw_signal.sumo.trafficlight.getPhase("TL_SW")
        sw_signal_before = sw_signal.sumo.trafficlight.getRedYellowGreenState("TL_SW")

        # Esecuzione delle azioni nell'ambiente
        observations, rewards, terminateds, truncateds, infos = env.step(actions)

        # Accumulo delle ricompense
        for agent_id in actions:
            episode_rewards[agent_id] += rewards[agent_id]

        state = observations
        step_count += 1
        write_tlse_snapshot(diagnostic_writer, traffic_signal, lane_links, step_count, actions["TL_SE"], phase_before, signal_before)
        diagnostic_file.flush()
        write_tlse_snapshot(sw_diagnostic_writer, sw_signal, sw_lane_links,
                            step_count, actions["TL_SW"], sw_phase_before, sw_signal_before)
        write_outgoing_snapshot(sw_outgoing_writer, sw_signal, step_count)
        sw_diagnostic_file.flush()
        sw_context_file.flush()
        sw_outgoing_file.flush()

    # Salvataggio delle reward della valutazione
    with open(f"{output_dir}/evaluation_rewards.csv", mode="w", newline="") as file:

        writer = csv.writer(file)
        writer.writerow(["Agent_ID", "Total_Reward"])

        for agent_id in agent_ids:
            writer.writerow([agent_id, episode_rewards[agent_id]])

    # Risultati sul terminale
    print("\nValutazione DQN completata!")
    print(f"Step eseguiti: {step_count}")

    for agent_id in agent_ids:
        print(f"{agent_id}: Reward = {episode_rewards[agent_id]:.4f}")

    env.unwrapped.env.save_csv(
        f"{output_dir}/dqn_evaluation",
        1
    )

finally:
    if stop_event_diversions is not None:
        stop_event_diversions()
    if sw_original_update is not None:
        sw_signal.update = sw_original_update
    sw_diagnostic_file.close()
    sw_context_file.close()
    sw_outgoing_file.close()
    diagnostic_file.close()
    try:
        for signal in env.unwrapped.env.traffic_signals.values():
            if getattr(signal, "red_guard_enabled", False):
                signal.save_red_guard(f"{output_dir}/{signal.id}_guard")
    finally:
        env.close()