from pathlib import Path
import csv
from sumo_rl.environment.env import parallel_env
from evaluate.events.road_events import create_event, attach_event_diversions


def main():
    seed = 45
    scenario = "high"
    event_seed = 5
    use_events = True

    output_root = Path("outputs/grid4/fixed_time")
    if use_events:
        output_dir = (
            output_root / f"evaluation_{scenario}_events"
            / f"seed{seed}_event{event_seed}"
        )
    else:
        output_dir = output_root / f"evaluation_{scenario}" / f"seed{seed}"

    output_dir.mkdir(parents=True, exist_ok=True)
    event_file = None
    additional_sumo_cmd = (
        "--additional-files sumo_rl/nets/grid4/vtypes.xml --no-step-log true"
    )
    if use_events:
        event_file = create_event(output_dir=output_dir, seed=event_seed)
        additional_sumo_cmd = (
            f"--additional-files sumo_rl/nets/grid4/vtypes.xml,{event_file} "
            f"--stop-output {output_dir}/event_stops.xml "
            "--device.rerouting.mode 8 --no-step-log true"
        )

    csv_prefix = str(output_dir / "fixed_evaluation")

    env = parallel_env(
        net_file="sumo_rl/nets/grid4/grid4.net.xml",
        route_file=f"sumo_rl/nets/grid4/routes/traffic_{scenario}.rou.xml",
        out_csv_name=csv_prefix,
        use_gui=False,
        single_agent=False,
        fixed_ts=True,
        sumo_seed=seed,
        num_seconds=3600,
        delta_time=5,
        yellow_time=2,
        min_green=5,
        reward_fn="diff-waiting-time",
        additional_sumo_cmd=additional_sumo_cmd,
    )
    stop_event_diversions = None
    try:
        state, info = env.reset()
        if event_file is not None:
            stop_event_diversions = attach_event_diversions(
                env.unwrapped.env, event_file
            )
        totals = {a: 0.0 for a in env.possible_agents}
        step_count = 0
        while env.agents:
            # The wrapper requires valid actions, which Fixed-Time ignores.
            actions = {a: 0 for a in env.agents}
            state, rewards, terminateds, truncateds, infos = env.step(actions)
            for a, reward in rewards.items():
                totals[a] += reward
            step_count += 1

        env.unwrapped.env.save_csv(csv_prefix, 1)
        with (output_dir / "evaluation_rewards.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Agent_ID", "Total_Reward"])
            writer.writerows(totals.items())
        print(f"Fixed-Time evaluation complete (seed={seed}, steps={step_count}).")
        print(f"Results saved to {output_dir}")
    finally:
        if stop_event_diversions is not None:
            stop_event_diversions()
        env.close()


if __name__ == "__main__":
    main()