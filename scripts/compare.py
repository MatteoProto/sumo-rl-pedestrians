"""python -m scripts.compare --run outputs/experiments/grid4_independent"""
import argparse
from traffic_experiments.evaluation.report import compare


def main():
    parser = argparse.ArgumentParser(description="Compare matched model and fixed-time results")
    parser.add_argument("--run", required=True)
    parser.add_argument("--tag", default="default")
    args = parser.parse_args()
    print("Reports:", *compare(args.run, tag=args.tag), sep="\n  ")

if __name__ == "__main__":
    main()
