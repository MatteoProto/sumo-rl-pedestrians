"""python -m scripts.compare_models --runs outputs/experiments/a outputs/experiments/b"""
import argparse
from traffic_experiments.evaluation.cross_model import compare_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--tag", default="default")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(compare_models(args.runs, tag=args.tag, output_file=args.output))

if __name__ == "__main__":
    main()
