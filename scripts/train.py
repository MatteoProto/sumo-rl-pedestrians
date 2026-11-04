"""python -m scripts.train --config configs/grid4_independent.json"""
import argparse
from traffic_experiments.training.runner import train


def main():
    parser = argparse.ArgumentParser(description="Train a configured traffic RL model")
    parser.add_argument("--config", required=True, help="JSON experiment file")
    args = parser.parse_args()
    print(f"Saved experiment to: {train(args.config)}")

if __name__ == "__main__":
    main()
