"""Generate reproducible SUMO events shared by all controllers.

The seed selects both the event type and the affected lane.
Original network and event files are left unchanged.
"""

import csv
import json
import random
from pathlib import Path
import xml.etree.ElementTree as ET

from sumolib.net import readNet


def create_event(output_dir, seed=1,
                net_file="sumo_rl/nets/grid4/grid4.net.xml"):
    """Return the XML path for a randomly selected accident or roadworks event.

    Each event type has probability 1/2. Use the same seed and network for
    every controller, or share the generated XML directly.

    Accident: requested insertion at 900 s, stopped for 600 s at lane midpoint.
    Roadworks: one lane closed from 600 to 2400 s.
    Verify the actual accident insertion time in SUMO.
    """
    rng = random.Random(seed)
    event_type = rng.choice(("accident", "roadworks"))

    net = readNet(str(net_file))
    junctions = {"TL_NW", "TL_NE", "TL_SW", "TL_SE"}
    candidates = []
    for edge in net.getEdges():
        if (edge.getFromNode().getID() not in junctions
                or edge.getToNode().getID() not in junctions):
            continue
        for lane in edge.getLanes():
            successors = sorted({
                c.getToLane().getEdge().getID()
                for c in lane.getOutgoing()
                if c.getToLane().allows("passenger")
            })
            if lane.allows("passenger") and lane.getLength() > 20 and successors:
                candidates.append((lane.getID(), edge.getID(), successors))
    if not candidates:
        raise ValueError("No suitable internal vehicle lane in the specified network")

    lane_id, edge_id, successors = rng.choice(sorted(candidates))
    lane = net.getLane(lane_id)
    edge = net.getEdge(edge_id)
    root = ET.Element("additional")
    details = {"event_type": event_type, "event_seed": seed,
               "lane_id": lane_id, "edge_id": edge_id}

    if event_type == "accident":
        next_edge = rng.choice(successors)
        position = round(lane.getLength() / 2, 2)
        ET.SubElement(root, "vType", id="accident_car", vClass="passenger",
                      length="5.0", accel="2.6", decel="4.5",
                      maxSpeed="13.89", color="255,0,0")
        vehicle = ET.SubElement(
            root, "vehicle", id="accident_01", type="accident_car",
            depart="900", departLane=str(lane.getIndex()),
            departPos="stop", departSpeed="0",
        )
        ET.SubElement(vehicle, "route", edges=f"{edge_id} {next_edge}")
        ET.SubElement(vehicle, "stop", lane=lane_id, endPos=str(position),
                      duration="600", parking="false")
        details.update(requested_start_s=900, duration_s=600,
                       position_m=position, route=[edge_id, next_edge])
    else:
        approaches = sorted(e.getID() for e in net.getEdges()
                            if e.getToNode() == edge.getFromNode()
                            and any(l.allows("passenger") for l in e.getLanes()))
        if not approaches:
            raise ValueError("No approach edges available for roadworks")
        rerouter = ET.SubElement(root, "rerouter", id="roadworks",
                                 edges=" ".join(approaches), probability="1.0")
        interval = ET.SubElement(rerouter, "interval", begin="600", end="2400")
        ET.SubElement(interval, "closingLaneReroute", id=lane_id)
        details.update(start_s=600, end_s=2400, approach_edges=approaches)

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    xml_path = directory / f"{event_type}.add.xml"
    ET.indent(root)
    ET.ElementTree(root).write(xml_path, encoding="UTF-8", xml_declaration=True)
    (directory / "event.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Event {event_type}: lane {lane_id}, event seed {seed}")
    return str(xml_path)


def attach_event_diversions(env, event_file):
    """Attach planned-roadworks detours after env.reset(); return a cleanup function.

    Call with the underlying SumoEnvironment (env.unwrapped.env).
    SUMO computes each detour using the vehicle's class and legal connections.
    The destination is preserved. Only roadworks receive advance information;
    accident behavior is unchanged. No lane or signal permissions are edited.
    """
    directory = Path(event_file).parent
    details = json.loads((directory / "event.json").read_text(encoding="utf-8"))
    if details["event_type"] != "roadworks":
        return lambda: None

    edge_id = details["edge_id"]
    start = float(details["start_s"])
    end = float(details["end_s"])
    notice_start = max(0.0, start - 60.0)
    details.update(diversion_notice_s=60, diversion_start_s=notice_start,
                   diversion_policy="avoid_affected_edge_keep_destination")
    (directory / "event.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log = (directory / "event_diversions.csv").open("w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    writer.writerow(["time_s", "vehicle_id", "status", "old_route", "new_route"])
    original_step = env._sumo_step
    pending = set()
    initialized = False

    def step_with_diversions():
        nonlocal initialized
        original_step()
        sumo = env.sumo
        now = float(sumo.simulation.getTime())
        if not notice_start <= now < end:
            return
        if not initialized:
            pending.update(sumo.vehicle.getIDList())
            initialized = True
        pending.update(sumo.simulation.getDepartedIDList())
        arrived = set(sumo.simulation.getArrivedIDList())
        pending.difference_update(arrived)
        for vehicle_id in sorted(pending.copy()):
            # Vehicles inside a junction are reconsidered on the next step.
            road_id = sumo.vehicle.getRoadID(vehicle_id)
            if not road_id or road_id.startswith(":"):
                continue
            pending.remove(vehicle_id)
            route = tuple(sumo.vehicle.getRoute(vehicle_id))
            index = sumo.vehicle.getRouteIndex(vehicle_id)
            remaining = route[index:]
            if edge_id not in remaining:
                continue
            if remaining[0] == edge_id:
                writer.writerow([now, vehicle_id, "already_on_affected_edge",
                                 " ".join(remaining), " ".join(remaining)])
                continue

            # A personal route cost represents advance diversion signage.
            # currentTravelTimes=False makes SUMO use this personal cost.
            # SUMO still checks directions, turns and vehicle permissions.
            sumo.vehicle.setAdaptedTraveltime(vehicle_id, edge_id, 1_000_000.0)
            try:
                sumo.vehicle.rerouteTraveltime(vehicle_id, currentTravelTimes=False)
                new_route = tuple(sumo.vehicle.getRoute(vehicle_id))[
                    sumo.vehicle.getRouteIndex(vehicle_id):
                ]
            finally:
                sumo.vehicle.setAdaptedTraveltime(vehicle_id, edge_id)
            if new_route[-1] != remaining[-1]:
                raise RuntimeError(f"Diversion changed destination for {vehicle_id}")
            status = "diverted" if edge_id not in new_route else "no_detour"
            writer.writerow([now, vehicle_id, status,
                             " ".join(remaining), " ".join(new_route)])
        log.flush()

    env._sumo_step = step_with_diversions

    def cleanup():
        env._sumo_step = original_step
        log.close()

    return cleanup
