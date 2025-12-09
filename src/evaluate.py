from pathlib import Path
import json

RESULTS_DIR = Path("results")


def evaluate_models():
    """
    Read all metrics_*.json files in results/ and print them.
    """
    if not RESULTS_DIR.exists():
        print("results/ directory not found. Run training first.")
        return

    metric_files = sorted(RESULTS_DIR.glob("metrics_*.json"))
    if not metric_files:
        print("No metrics_*.json files found in results/.")
        return

    for path in metric_files:
        print(f"\n=== Metrics for {path.name} ===")
        with open(path, "r") as f:
            metrics = json.load(f)
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}" if isinstance(v, (float, int)) else f"{k}: {v}")


if __name__ == "__main__":
    evaluate_models()
