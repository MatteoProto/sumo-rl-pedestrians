from traffic_experiments.training.runner import train

if __name__ == "__main__":
    run_dir = train("configs/grid4_guard.json")
    print(f"Training completato: {run_dir}")