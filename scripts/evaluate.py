"""python -m scripts.evaluate --run outputs/experiments/grid4_independent"""
import argparse
from traffic_experiments.evaluation.runner import evaluate


def main():
    parser = argparse.ArgumentParser(description="Evaluate an existing saved model")
    parser.add_argument("--run", required=True, help="Training experiment directory")
    parser.add_argument("--tag", default="default", help="Unique output label for this evaluation")
    parser.add_argument("--config", default=None, help="Optional different deployment scenario JSON; must match policy dimensions")
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--controllers", nargs="+", choices=["model", "fixed"], default=None)
    parser.add_argument("--event-seeds", nargs="+", type=int, default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--guard-on", action="store_true")
    group.add_argument("--guard-off", action="store_true")
    parser.add_argument("--actions", action="store_true", help="Record policy-requested actions")
    args = parser.parse_args()
    guard = True if args.guard_on else False if args.guard_off else None
    result = evaluate(args.run, tag=args.tag, evaluation_config=args.config, scenarios=args.scenarios, seeds=args.seeds,
                      controllers=args.controllers, event_seeds=args.event_seeds,
                      guard_enabled=guard, record_actions=args.actions)
    print(f"Evaluation in {result}")

if __name__ == "__main__":
    main()
