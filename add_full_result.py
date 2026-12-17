import argparse
import csv
import re
from pathlib import Path


def extract_accuracy(log_path):
    text = log_path.read_text()

    match = re.search(
        r"Altogether Accuracy is:\s*([0-9.]+)",
        text
    )

    if not match:
        raise ValueError(f"Overall accuracy not found in {log_path}")

    return float(match.group(1))


def update_csv(csv_path, dataset, accuracy, log_path):
    rows = []

    if csv_path.exists():
        with csv_path.open("r", newline="") as file:
            rows = list(csv.DictReader(file))

    rows = [row for row in rows if row["dataset"] != dataset]

    rows.append({
        "dataset": dataset,
        "accuracy": f"{accuracy:.8f}",
        "score_log": str(log_path),
    })

    rows.sort(key=lambda row: row["dataset"].lower())

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["dataset", "accuracy", "score_log"]
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Add a dataset's full accuracy to the summary CSV."
    )
    parser.add_argument("dataset", help="Dataset name, e.g. R8 or Ohsumed_single")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    dataset_dir = args.results_dir / "full" / args.dataset
    log_path = dataset_dir / "score.log"
    csv_path = args.results_dir / "full" / "full_summary.csv"

    accuracy = extract_accuracy(log_path)
    update_csv(csv_path, args.dataset, accuracy, log_path)

    print(f"Dataset  : {args.dataset}")
    print(f"Accuracy : {accuracy:.4%}")
    print(f"CSV      : {csv_path}")


if __name__ == "__main__":
    main()
