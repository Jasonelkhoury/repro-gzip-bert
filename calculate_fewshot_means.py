from pathlib import Path
import re
import csv
import statistics

ROOT = Path("results_few_shots")

experiments = {
    "AG_NEWS": [5, 10, 50, 100],
    "kinnews": [5],
    "kirnews": [5],
    "filipino": [5],
    "swahili": [5],
    "DBpedia": [5, 10, 50, 100],
    "SogouNews": [5, 10, 50, 100],
    
}

results = []

print("=" * 85)
print(f"{'Dataset':<18} {'Shots':<10} {'Trials':<10} {'Mean':<12} {'Std':<12}")
print("=" * 85)

for dataset, shots_list in experiments.items():

    # AG_NEWS possède un répertoire supplémentaire
    if dataset == "AG_NEWS":
        directory = ROOT / "AG_NEWS" / "AG_NEWS"
    else:
        directory = ROOT / dataset

    for shots in shots_list:
        accuracies = []

        for trial in range(1, 6):
            log_file = (
                directory / f"{shots}shot" /
                f"trial_{trial}" / "run.log"
            )

            if not log_file.exists():
                print(f"Fichier manquant : {log_file}")
                continue

            content = log_file.read_text(errors="replace")

            matches = re.findall(
                r"accuracy\s*:\s*([0-9.]+)",
                content,
                re.IGNORECASE
            )

            if not matches:
                print(f"Accuracy introuvable : {log_file}")
                continue

            accuracies.append(float(matches[-1]))

        if not accuracies:
            continue

        mean = statistics.mean(accuracies)
        std = statistics.stdev(accuracies) if len(accuracies) > 1 else 0

        print(
            f"{dataset:<18} {shots:<10} "
            f"{len(accuracies):<10} {mean:.4f}       {std:.4f}"
        )

        results.append({
            "dataset": dataset,
            "shots": shots,
            "trials": len(accuracies),
            "accuracies": ";".join(map(str, accuracies)),
            "mean": mean,
            "std": std,
        })

output_file = ROOT / "fewshot_summary.csv"

with output_file.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "dataset", "shots", "trials",
            "accuracies", "mean", "std"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

print("=" * 85)
print(f"Résumé enregistré dans : {output_file}")
