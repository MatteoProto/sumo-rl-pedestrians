"""Red Guard anti-starvation supervisor behavior for TrafficSignal.

The mixin retains the original decision and transition algorithms. It is
separated from TrafficSignal so those responsibilities can evolve independently.
"""


class RedGuardMixin:
    """Optional guard API mixed into TrafficSignal; no simulator or file I/O imports."""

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

    def guard_diagnostics(self):
        """Return copies of guard events and service-gap statistics, without file I/O."""
        return {
            "events": [dict(event) for event in self._guard_events],
            "summary": [
                {
                    "tls_id": self.id,
                    "link_index": index,
                    "max_demand_without_protected_green_s": peak,
                    "target_s": self.guard_max_red,
                    "target_exceeded": peak > self.guard_max_red,
                }
                for index, peak in self._guard_peak.items()
            ],
        }

