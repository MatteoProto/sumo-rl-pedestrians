"""This module contains the TrafficSignal class, which represents a traffic signal in the simulation."""

import os
import sys
from typing import Callable, List, Union


if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    raise ImportError("Please declare the environment variable 'SUMO_HOME'")
import numpy as np
from gymnasium import spaces


class TrafficSignal:
    """This class represents a Traffic Signal controlling an intersection.

    It is responsible for retrieving information and changing the traffic phase using the Traci API.

    IMPORTANT: It assumes that the traffic phases defined in the .net file are of the form:
        [green_phase, yellow_phase, green_phase, yellow_phase, ...]
    Currently it is not supporting all-red phases (but should be easy to implement it).

    # Observation Space
    The default observation for each traffic signal agent is a vector:

    obs = [phase_one_hot, min_green, lane_1_density,...,lane_n_density, lane_1_queue,...,lane_n_queue]

    - ```phase_one_hot``` is a one-hot encoded vector indicating the current active green phase
    - ```min_green``` is a binary variable indicating whether min_green seconds have already passed in the current phase
    - ```lane_i_density``` is the number of vehicles in incoming lane i dividided by the total capacity of the lane
    - ```lane_i_queue``` is the number of queued (speed below 0.1 m/s) vehicles in incoming lane i divided by the total capacity of the lane

    You can change the observation space by implementing a custom observation class. See :py:class:`sumo_rl.environment.observations.ObservationFunction`.

    # Action Space
    Action space is discrete, corresponding to which green phase is going to be open for the next delta_time seconds.

    # Reward Function
    The default reward function is 'diff-waiting-time'. You can change the reward function by implementing a custom reward function and passing to the constructor of :py:class:`sumo_rl.environment.env.SumoEnvironment`.
    """

    # Default min gap of SUMO (see https://sumo.dlr.de/docs/Simulation/Safety.html). Should this be parameterized?
    MIN_GAP = 2.5
    MIN_GAP_PEDESTRIAN = 0.5

    def __init__(
        self,
        env,
        ts_id: str,
        delta_time: int,
        yellow_time: int,
        min_green: int,
        max_green: int,
        enforce_max_green: bool,
        begin_time: int,
        reward_fn: Union[str, Callable, List],
        reward_weights: List[float],
        sumo,
    ):
        """Initializes a TrafficSignal object.

        Args:
            env (SumoEnvironment): The environment this traffic signal belongs to.
            ts_id (str): The id of the traffic signal.
            delta_time (int): The time in seconds between actions.
            yellow_time (int): The time in seconds of the yellow phase.
            min_green (int): The minimum time in seconds of the green phase.
            max_green (int): The maximum time in seconds of the green phase.
            enforce_max_green (bool): If True, the traffic signal will always change phase after max green seconds.
            begin_time (int): The time in seconds when the traffic signal starts operating.
            reward_fn (Union[str, Callable]): The reward function. Can be a string with the name of the reward function or a callable function.
            reward_weights (List[float]): The weights of the reward function.
            sumo (Sumo): The Sumo instance.
        """
        self.id = ts_id
        self.env = env
        self.delta_time = delta_time
        self.yellow_time = yellow_time
        self.min_green = min_green
        self.max_green = max_green
        self.enforce_max_green = enforce_max_green
        self.green_phase = 0
        self.is_yellow = False
        self.time_since_last_phase_change = 0
        self.next_action_time = begin_time
        self.last_ts_waiting_time = 0.0
        self.last_reward = None
        self.red_guard_enabled = False
        self.reward_fn = reward_fn
        self.reward_weights = reward_weights
        self.sumo = sumo

        if type(self.reward_fn) is list:
            self.reward_dim = len(self.reward_fn)
            self.reward_list = [self._get_reward_fn_from_string(reward_fn) for reward_fn in self.reward_fn]
        else:
            self.reward_dim = 1
            self.reward_list = [self._get_reward_fn_from_string(self.reward_fn)]

        if self.reward_weights is not None:
            self.reward_dim = 1  # Since it will be scalarized

        self.reward_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.reward_dim,), dtype=np.float32)

        self._build_phases()

        self.lanes = list(
            dict.fromkeys(self.sumo.trafficlight.getControlledLanes(self.id))
        )  # Remove duplicates and keep order
        # Get lane types (pedestrian or vehicle) used for different computations
        self.lanes_type = {lane: "pedestrian" if self.sumo.lane.getAllowed(lane) == ('pedestrian',) else "vehicle" for lane in self.lanes}
        self.out_lanes = [link[0][1] for link in self.sumo.trafficlight.getControlledLinks(self.id) if link]
        self.out_lanes = list(set(self.out_lanes))
        self.out_lanes_type = {lane: "pedestrian" if self.sumo.lane.getAllowed(lane) == ('pedestrian',) else "vehicle" for lane in self.out_lanes}
        self.lanes_length = {lane: self.sumo.lane.getLength(lane) for lane in self.lanes + self.out_lanes}

        self.observation_fn = self.env.observation_class(self)
        self.observation_space = self.observation_fn.observation_space()
        self.action_space = spaces.Discrete(self.num_green_phases)

    def _get_reward_fn_from_string(self, reward_fn):
        if type(reward_fn) is str:
            if reward_fn in TrafficSignal.reward_fns.keys():
                return TrafficSignal.reward_fns[reward_fn]
            else:
                raise NotImplementedError(f"Reward function {reward_fn} not implemented")
        return reward_fn

    def _build_phases(self):
        phases = self.sumo.trafficlight.getAllProgramLogics(self.id)[0].phases
        if self.env.fixed_ts:
            self.num_green_phases = len(phases) // 2  # Number of green phases == number of phases (green+yellow) divided by 2
            return

        self.green_phases = []
        self.yellow_dict = {}
        for phase in phases:
            state = phase.state
            if "y" not in state and (state.count("r") + state.count("s") != len(state)):
                self.green_phases.append(self.sumo.trafficlight.Phase(60, state))
        self.num_green_phases = len(self.green_phases)
        self.all_phases = self.green_phases.copy()

        for i, p1 in enumerate(self.green_phases):
            for j, p2 in enumerate(self.green_phases):
                if i == j:
                    continue
                yellow_state = ""
                for s in range(len(p1.state)):
                    if (p1.state[s] == "G" or p1.state[s] == "g") and (p2.state[s] == "r" or p2.state[s] == "s"):
                        yellow_state += "y"
                    else:
                        yellow_state += p1.state[s]
                self.yellow_dict[(i, j)] = len(self.all_phases)
                self.all_phases.append(self.sumo.trafficlight.Phase(self.yellow_time, yellow_state))

        programs = self.sumo.trafficlight.getAllProgramLogics(self.id)
        logic = programs[0]
        logic.type = 0
        logic.phases = self.all_phases
        self.sumo.trafficlight.setProgramLogic(self.id, logic)
        self.sumo.trafficlight.setRedYellowGreenState(self.id, self.all_phases[0].state)

    @property
    def time_to_act(self):
        """Returns True if the traffic signal should act in the current step."""
        return self.next_action_time == self.env.sim_step

    def update(self):
        """Updates the traffic signal state.

        If the traffic signal should act, it will set the next green phase and update the next action time.
        """
        self.time_since_last_phase_change += 1
        if self.red_guard_enabled:
            if self.is_yellow and self.time_since_last_phase_change >= self.yellow_time:
                self._guard_finish_transition()
            self._guard_tick()
        elif self.is_yellow and self.time_since_last_phase_change == self.yellow_time:
            self.sumo.trafficlight.setRedYellowGreenState(self.id, self.all_phases[self.green_phase].state)
            self.is_yellow = False

    def set_next_phase(self, new_phase: int):
        """Sets what will be the next green phase and sets yellow phase if the next phase is different than the current.

        Args:
            new_phase (int): Number between [0 ... num_green_phases]
        """
        new_phase = int(new_phase)
        if self.red_guard_enabled:
            self.guard_last_requested_action = new_phase
            if self.is_yellow:
                self.guard_last_applied_action = self.green_phase
                self.next_action_time = self.env.sim_step + self.delta_time
                return
            new_phase = self._guard_choose_phase(new_phase)
            self.guard_last_applied_action = new_phase
            if new_phase != self.guard_last_requested_action:
                self._guard_event("action_override", requested=self.guard_last_requested_action, applied=new_phase)


        # Ensure max green time is enforced if needed
        if self.enforce_max_green and new_phase == self.green_phase and self.time_since_last_phase_change >= self.max_green:
            new_phase = (self.green_phase + 1) % self.num_green_phases  # Next phase is activated

        if self.green_phase == new_phase or self.time_since_last_phase_change < self.yellow_time + self.min_green:
            # self.sumo.trafficlight.setPhase(self.id, self.green_phase)
            self.sumo.trafficlight.setRedYellowGreenState(self.id, self.all_phases[self.green_phase].state)
            self.next_action_time = self.env.sim_step + self.delta_time
        else:
            # self.sumo.trafficlight.setPhase(self.id, self.yellow_dict[(self.green_phase, new_phase)])  # turns yellow
            if self.red_guard_enabled:
                self._guard_start_transition(new_phase)
            else:
                self.sumo.trafficlight.setRedYellowGreenState(
                    self.id, self.all_phases[self.yellow_dict[(self.green_phase, new_phase)]].state
                )
            self.green_phase = new_phase
            self.next_action_time = self.env.sim_step + self.delta_time
            self.is_yellow = True
            self.time_since_last_phase_change = 0

    def configure_red_guard(self, max_red=120.0, pedestrian_clearance_speed=0.8):
        """Enable a demand-aware anti-starvation supervisor after env.reset().

        120 s is a monitored service target, NOT an unconditional waiting-time
        guarantee. Protected G resets the timer; permissive g does not, because
        yielding traffic may otherwise be ignored indefinitely. Clearances
        take precedence over deadlines. No observation/action dimensions change.
        """
        if self.env.fixed_ts:
            raise ValueError("The red guard is only for agent-controlled signals")
        if max_red <= 0 or pedestrian_clearance_speed <= 0:
            raise ValueError("Guard timing parameters must be positive")
        self.guard_max_red = float(max_red)
        self._guard_links = self.sumo.trafficlight.getControlledLinks(self.id)
        self._guard_ped_crossings = {}
        self._guard_vehicle_lanes = set()
        self._guard_ped_sources = {}
        for index, group in enumerate(self._guard_links):
            for incoming, outgoing, via in group or ():
                if self.lanes_type[incoming] == "pedestrian":
                    source = self.sumo.lane.getEdgeID(incoming)
                    crossing = self.sumo.lane.getEdgeID(outgoing)
                    self._guard_ped_sources.setdefault(source, set()).add(index)
                    self._guard_ped_crossings.setdefault(index, set()).add(crossing)
                else:
                    self._guard_vehicle_lanes.add(incoming)
        self._guard_cover = [
            {i for i, signal in enumerate(phase.state) if signal == "G"}
            for phase in self.green_phases
        ]
        all_movements = {i for i, group in enumerate(self._guard_links) if group}
        if not all_movements <= set().union(*self._guard_cover):
            raise ValueError("A demanded movement has no protected green phase")
        crossing_lengths = []
        for crossings in self._guard_ped_crossings.values():
            for crossing in crossings:
                # Crossing edges in grid4 have a single pedestrian lane.
                crossing_lengths.append(self.sumo.lane.getLength(crossing + "_0"))
        # Scheduling estimate only. Actual occupied crossings always hold the release.
        self._guard_clearance_estimate = (
            max(crossing_lengths, default=0.0) / pedestrian_clearance_speed + 2.0
        )
        self._guard_since = {}
        self._guard_peak = {i: 0.0 for i in all_movements}
        self._guard_breached = set()
        self._guard_plan = []
        self._guard_cover_cache = {}
        self._guard_events = []
        self._guard_blocked_crossings = set()
        self._guard_service_start = None
        self._guard_clearance_state = None
        self.guard_last_requested_action = None
        self.guard_last_applied_action = None
        self.red_guard_enabled = True
        self._guard_tick()
        full_plan = self._guard_make_plan(all_movements)
        self.guard_estimated_sweep_s = self._guard_plan_cost(full_plan)
        if self.guard_estimated_sweep_s + self.delta_time > self.guard_max_red:
            self.red_guard_enabled = False
            raise ValueError(
                f"{self.id}: estimated full service sweep exceeds max_red; "
                "review phases/timing rather than claiming a 120-second guarantee"
            )

    def _guard_demand(self):
        demand = set()
        vehicles = set()
        for lane in self._guard_vehicle_lanes:
            vehicles.update(self.sumo.lane.getLastStepVehicleIDs(lane))
        for vehicle in vehicles:
            # Only stopped users request service; identify the actual turn,
            # not every possible movement of a multi-turn incoming lane.
            for tls_id, link_index, distance, state in self.sumo.vehicle.getNextTLS(vehicle):
                if tls_id == self.id:
                    demand.add(int(link_index))
                    break
        for edge, indices in self._guard_ped_sources.items():
            persons = self.sumo.edge.getLastStepPersonIDs(edge)
            if any(0 <= self.sumo.person.getSpeed(person) < 0.1 for person in persons):
                # grid4 has one outgoing controlled crossing per waiting area.
                # Multiple controlled exits are conservatively all requested.
                demand.update(indices)
        return demand

    def _guard_tick(self):
        now = float(self.env.sim_step)
        signal = self.sumo.trafficlight.getRedYellowGreenState(self.id)
        demand = self._guard_demand()
        for index in self._guard_peak:
            if index not in demand or signal[index] == "G":
                self._guard_since.pop(index, None)
                self._guard_breached.discard(index)
                continue
            self._guard_since.setdefault(index, now)
            age = now - self._guard_since[index]
            self._guard_peak[index] = max(self._guard_peak[index], age)
            if age > self.guard_max_red and index not in self._guard_breached:
                self._guard_breached.add(index)
                self._guard_event("limit_exceeded", index=index, age=age)

    def _guard_event(self, kind, index="", age="", requested="", applied=""):
        self._guard_events.append(dict(
            time_s=float(self.env.sim_step), tls_id=self.id, event=kind,
            link_index=index, demand_without_protected_green_s=age,
            requested_action=requested, applied_action=applied,
        ))

    def _guard_make_plan(self, movements):
        # Small grid4 action space: find a minimum phase cover instead of
        # blindly cycling through all 13 actions, including redundant phases.
        from itertools import combinations
        if not movements:
            return []
        key = frozenset(movements)
        subset = self._guard_cover_cache.get(key)
        if subset is None:
            candidates = [i for i, cover in enumerate(self._guard_cover) if cover & movements]
            for count in range(1, len(candidates) + 1):
                subset = next((combo for combo in combinations(candidates, count)
                               if movements <= set().union(*(self._guard_cover[i] for i in combo))), None)
                if subset is not None:
                    break
            if subset is None:
                raise ValueError("No phase schedule covers demanded movements")
            self._guard_cover_cache[key] = subset
        remaining = set(movements)
        available = list(subset)
        ordered = []
        while remaining:
            oldest = min(remaining, key=lambda i: (self._guard_since.get(i, float(self.env.sim_step)), i))
            eligible = [i for i in available if oldest in self._guard_cover[i]]
            selected = max(eligible, key=lambda i: (len(self._guard_cover[i] & remaining), -i))
            ordered.append(selected)
            remaining -= self._guard_cover[selected]
            available.remove(selected)
        return ordered

    def _guard_plan_cost(self, plan):
        from math import ceil
        total = max(0.0, self.yellow_time + self.min_green - self.time_since_last_phase_change)
        previous = self.green_phase
        for phase in plan:
            if phase == previous:
                continue
            old_state = self.green_phases[previous].state
            next_state = self.green_phases[phase].state
            closing_pedestrians = any(
                old_state[i] in "Gg" and next_state[i] not in "Gg"
                for i in self._guard_ped_crossings
            )
            clearance = max(self.yellow_time, self._guard_clearance_estimate if closing_pedestrians else 0)
            total += ceil((clearance + self.min_green) / self.delta_time) * self.delta_time
            previous = phase
        return total

    def _guard_choose_phase(self, requested):
        self._guard_tick()
        now = float(self.env.sim_step)
        if self._guard_plan:
            if self.green_phase == self._guard_plan[0] and not self.is_yellow:
                if self._guard_service_start is None:
                    self._guard_service_start = now
                if now - self._guard_service_start >= self.min_green:
                    # Replan after each completed service so newly arrived
                    # requests enter deadline order instead of waiting behind
                    # a stale, non-preemptible multi-phase plan.
                    self._guard_plan = []
                    self._guard_service_start = None
            if self._guard_plan:
                return self._guard_plan[0]
        if not self._guard_since:
            return requested
        plan = self._guard_make_plan(set(self._guard_since))
        oldest_age = now - min(self._guard_since.values())
        lead = self._guard_plan_cost(plan) + self.delta_time
        if oldest_age + lead >= self.guard_max_red:
            self._guard_plan = plan
            self._guard_service_start = None
            self._guard_event("service_plan_started", age=oldest_age)
            return plan[0]
        return requested

    def _guard_start_transition(self, new_phase):
        old = self.sumo.trafficlight.getRedYellowGreenState(self.id)
        new = self.green_phases[new_phase].state
        self._guard_blocked_crossings = set()
        # Stop new pedestrian entries before waiting for those already crossing.
        transition = list(self.all_phases[self.yellow_dict[(self.green_phase, new_phase)]].state)
        for index, crossings in self._guard_ped_crossings.items():
            if old[index] in "Gg" and new[index] not in "Gg":
                transition[index] = "r"
                self._guard_blocked_crossings.update(crossings)
        # After yellow, keep only the greens already present in the old
        # phase and retained in the target phase. No red-to-green movement is
        # opened until the closing pedestrian crossings are empty.
        self._guard_clearance_state = "".join(
            "r" if signal in "yY" else signal for signal in transition
        )
        self.sumo.trafficlight.setRedYellowGreenState(self.id, "".join(transition))

    def _guard_finish_transition(self):
        occupied = any(
            self.sumo.edge.getLastStepPersonIDs(edge)
            for edge in self._guard_blocked_crossings
        )
        if occupied:
            # Preserve unchanged greens rather than stopping the entire
            # junction. Closing movements stay red; new target greens remain
            # blocked. An occupied crossing is never released by a timeout.
            clearance = self._guard_clearance_state
            if clearance is None:
                clearance = "r" * len(self.green_phases[0].state)
            self.sumo.trafficlight.setRedYellowGreenState(self.id, clearance)
            return
        self.sumo.trafficlight.setRedYellowGreenState(self.id, self.green_phases[self.green_phase].state)
        self.is_yellow = False
        self.time_since_last_phase_change = self.yellow_time
        self._guard_blocked_crossings = set()
        self._guard_clearance_state = None

    def save_red_guard(self, prefix):
        """Write interventions and measured service-gap maxima, even on interruption."""
        import csv
        from pathlib import Path
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        fields = ["time_s", "tls_id", "event", "link_index", "demand_without_protected_green_s", "requested_action", "applied_action"]
        with open(str(prefix) + "_events.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self._guard_events)
        with open(str(prefix) + "_summary.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["tls_id", "link_index", "max_demand_without_protected_green_s", "target_s", "target_exceeded"])
            for index, peak in self._guard_peak.items():
                writer.writerow([self.id, index, peak, self.guard_max_red, peak > self.guard_max_red])


    def compute_observation(self):
        """Computes the observation of the traffic signal."""
        return self.observation_fn()

    def compute_reward(self) -> Union[float, np.ndarray]:
        """Computes the reward of the traffic signal. If it is a list of rewards, it returns a numpy array."""
        if self.reward_dim == 1:
            self.last_reward = self.reward_list[0](self)
        else:
            self.last_reward = np.array([reward_fn(self) for reward_fn in self.reward_list], dtype=np.float32)
            if self.reward_weights is not None:
                self.last_reward = np.dot(self.last_reward, self.reward_weights)  # Linear combination of rewards

        return self.last_reward

    def _pressure_reward(self):
        return self.get_pressure()

    def _average_speed_reward(self):
        return self.get_average_speed()

    def _queue_reward(self):
        return -self.get_total_queued()

    def _co2_reward(self):
        return -self.get_total_co2()

    def _diff_waiting_time_reward(self):
        ts_wait = sum(self.get_accumulated_waiting_time_per_lane()) / 100.0
        reward = self.last_ts_waiting_time - ts_wait
        self.last_ts_waiting_time = ts_wait
        return reward

    def _observation_fn_default(self):
        phase_id = [1 if self.green_phase == i else 0 for i in range(self.num_green_phases)]  # one-hot encoding
        min_green = [0 if self.time_since_last_phase_change < self.min_green + self.yellow_time else 1]
        density = self.get_lanes_density()
        queue = self.get_lanes_queue()
        observation = np.array(phase_id + min_green + density + queue, dtype=np.float32)
        return observation

    """
    def get_accumulated_waiting_time_per_lane(self) -> List[float]:

        wait_time_per_lane = []
        for lane in self.lanes:
            veh_list = self.sumo.lane.getLastStepVehicleIDs(lane)
            wait_time = 0.0
            for veh in veh_list:
                veh_lane = self.sumo.vehicle.getLaneID(veh)
                acc = self.sumo.vehicle.getAccumulatedWaitingTime(veh)
                if veh not in self.env.vehicles:
                    self.env.vehicles[veh] = {veh_lane: acc}
                else:
                    self.env.vehicles[veh][veh_lane] = acc - sum(
                        [self.env.vehicles[veh][lane] for lane in self.env.vehicles[veh].keys() if lane != veh_lane]
                    )
                wait_time += self.env.vehicles[veh][veh_lane]
            wait_time_per_lane.append(wait_time)
        return wait_time_per_lane """
    
    def get_accumulated_waiting_time_per_lane(self) -> List[float]:
        """Returns the accumulated waiting time per lane.

        Returns:
            List[float]: List of accumulated waiting time of each intersection lane.
        """
        wait_time_per_lane = []
        for lane in self.lanes:
            wait_time = self.get_lane_accumulated_waiting_time_pedestrians(lane) if self.lanes_type[lane] == "pedestrian" else self.get_lane_accumulated_waiting_time_vehicles(lane)
            wait_time_per_lane.append(wait_time)
        return wait_time_per_lane

    def get_lane_accumulated_waiting_time_vehicles(self, lane) -> float:
        veh_list = self.sumo.lane.getLastStepVehicleIDs(lane)
        wait_time = 0.0
        for veh in veh_list:
            veh_lane = self.sumo.vehicle.getLaneID(veh)
            acc = self.sumo.vehicle.getAccumulatedWaitingTime(veh)
            if veh not in self.env.vehicles:
                self.env.vehicles[veh] = {veh_lane: acc}
            else:
                self.env.vehicles[veh][veh_lane] = acc - sum(
                    [self.env.vehicles[veh][lane] for lane in self.env.vehicles[veh].keys() if lane != veh_lane]
                )
            wait_time += self.env.vehicles[veh][veh_lane]
        return wait_time

    def get_lane_accumulated_waiting_time_pedestrians(self, lane) -> float:
        edge_id = self.sumo.lane.getEdgeID(lane)
        ped_list = self.sumo.edge.getLastStepPersonIDs(edge_id)
        wait_time = 0.0
        for ped in ped_list:
            wait_time += self.sumo.person.getWaitingTime(ped)
        return wait_time
    
    """
    def get_average_speed(self) -> float:
        avg_speed = 0.0
        vehs = self._get_veh_list()
        if len(vehs) == 0:
            return 1.0
        for v in vehs:
            avg_speed += self.sumo.vehicle.getSpeed(v) / self.sumo.vehicle.getAllowedSpeed(v)
        return avg_speed / len(vehs)
    """

    def get_average_speed(self) -> float:
        """Returns the average speed normalized by the maximum allowed speed of the vehicles in the intersection.

        Obs: If there are no vehicles in the intersection, it returns 1.0.
        """
        avg_speed = 0.0
        vehs = self._get_veh_list()
        peds = self._get_ped_list()
        valid_peds = [p for p in peds if self.sumo.person.getMaxSpeed(p) > 0]
        
        if len(vehs) == 0 and len(valid_peds) == 0:
            return 1.0
        for v in vehs:
            avg_speed += self.sumo.vehicle.getSpeed(v) / self.sumo.vehicle.getAllowedSpeed(v)
        for p in valid_peds:
            avg_speed += self.sumo.person.getSpeed(p) / self.sumo.person.getMaxSpeed(p)
        return avg_speed / (len(vehs) + len(valid_peds))

    def get_pressure(self):
        """Returns the pressure (#veh leaving - #veh approaching) of the intersection."""
        return sum(self.sumo.lane.getLastStepVehicleNumber(lane) for lane in self.out_lanes if self.out_lanes_type.get(lane) == "vehicle") - sum(
            self.sumo.lane.getLastStepVehicleNumber(lane) for lane in self.lanes if self.lanes_type.get(lane) == "vehicle"
        )

    """def get_out_lanes_density(self) -> List[float]:
        lanes_density = [
            self.sumo.lane.getLastStepVehicleNumber(lane)
            / (self.lanes_length[lane] / (self.MIN_GAP + self.sumo.lane.getLastStepLength(lane)))
            for lane in self.out_lanes
        ]
        return [min(1, density) for density in lanes_density]
        
    def get_lanes_density(self) -> List[float]:
        lanes_density = [
            self.sumo.lane.getLastStepVehicleNumber(lane)
            / (self.lanes_length[lane] / (self.MIN_GAP + self.sumo.lane.getLastStepLength(lane)))
            for lane in self.lanes
        ]
        return [min(1, density) for density in lanes_density]
        
        """
    
    def get_lanes_density(self) -> List[float]:
        """Returns the density [0,1] of the vehicles in the incoming lanes of the intersection.

        Obs: The density is computed as the number of vehicles divided by the number of vehicles that could fit in the lane.
        """
        lanes_density = [
            self.get_lane_density(lane)
            for lane in self.lanes
        ]
        return [min(1, density) for density in lanes_density]

    def get_out_lanes_density(self) -> List[float]:
            """Returns the density of the vehicles in the outgoing lanes of the intersection."""
            lanes_density = [
                self.get_lane_density(lane)
                for lane in self.out_lanes
            ]
            return [min(1, density) for density in lanes_density]
    
    def get_lane_density(self, lane: str) -> float:
        lane_type = self.lanes_type.get(lane) or self.out_lanes_type.get(lane)
        if lane_type == "vehicle":
            return self.sumo.lane.getLastStepVehicleNumber(lane) / (self.lanes_length[lane] / (self.MIN_GAP + self.sumo.lane.getLastStepLength(lane)))
        elif lane_type == "pedestrian":
            edge_id = self.sumo.lane.getEdgeID(lane)
            n = len(self.sumo.edge.getLastStepPersonIDs(edge_id))
            capacity = self.lanes_length[lane] / self.MIN_GAP_PEDESTRIAN
            return n / capacity if capacity > 0 else 0.0
        return 0.0

    """def get_lanes_queue(self) -> List[float]:
        lanes_queue = [
            self.sumo.lane.getLastStepHaltingNumber(lane)
            / (self.lanes_length[lane] / (self.MIN_GAP + self.sumo.lane.getLastStepLength(lane)))
            for lane in self.lanes
        ]
        return [min(1, queue) for queue in lanes_queue]"""

    def get_lanes_queue(self) -> List[float]:
        """Returns the queue [0,1] of the vehicles in the incoming lanes of the intersection.

        Obs: The queue is computed as the number of vehicles halting divided by the number of vehicles that could fit in the lane.
        """
        return [min(1, self.get_lane_queue(lane)) for lane in self.lanes]
    
    def get_lane_queue(self, lane: str) -> float:
        lane_type = self.lanes_type.get(lane) or self.out_lanes_type.get(lane)
        if lane_type == "vehicle":
            return self.sumo.lane.getLastStepHaltingNumber(lane) / (self.lanes_length[lane] / (self.MIN_GAP + self.sumo.lane.getLastStepLength(lane)))
        elif lane_type == "pedestrian":
            edge_id = self.sumo.lane.getEdgeID(lane)
            persons = self.sumo.edge.getLastStepPersonIDs(edge_id)
            n_waiting = sum(1 for p in persons if self.sumo.person.getWaitingTime(p) > 0)
            capacity = self.lanes_length[lane] / self.MIN_GAP_PEDESTRIAN
            return n_waiting / capacity if capacity > 0 else 0.0
        return 0.0

    def get_total_queued(self) -> int:
        """Returns the total number of vehicles halting in the intersection."""
        vehs = sum(self.sumo.lane.getLastStepHaltingNumber(lane) for lane in self.lanes if self.lanes_type.get(lane) == "vehicle")
        peds = sum(
            sum(1 for p in self.sumo.edge.getLastStepPersonIDs(self.sumo.lane.getEdgeID(lane)) if self.sumo.person.getWaitingTime(p) > 0)
            for lane in self.lanes if self.lanes_type.get(lane) == "pedestrian"
        )
        return vehs + peds

    def get_total_co2(self) -> float:
        """Returns the total CO2 emissions (mg/s) of the vehicles in the incoming lanes of the intersection."""
        return sum(self.sumo.lane.getCO2Emission(lane) for lane in self.lanes if self.lanes_type.get(lane) == "vehicle")

    def _get_veh_list(self):
        veh_list = []
        for lane in self.lanes:
            veh_list += self.sumo.lane.getLastStepVehicleIDs(lane)
        return veh_list
    
    def _get_ped_list(self):
        edges = set(self.sumo.lane.getEdgeID(lane) for lane in self.lanes)
        ped_list = []
        for edge_id in edges:
            ped_list += self.sumo.edge.getLastStepPersonIDs(edge_id)
        return ped_list

    @classmethod
    def register_reward_fn(cls, fn: Callable):
        """Registers a reward function.

        Args:
            fn (Callable): The reward function to register.
        """
        if fn.__name__ in cls.reward_fns.keys():
            raise KeyError(f"Reward function {fn.__name__} already exists")

        cls.reward_fns[fn.__name__] = fn

    reward_fns = {
        "diff-waiting-time": _diff_waiting_time_reward,
        "average-speed": _average_speed_reward,
        "queue": _queue_reward,
        "pressure": _pressure_reward,
        "co2": _co2_reward,
    }
