#!/usr/bin/env python3
"""
Ajoute le résultat full d'un dataset au CSV récapitulatif.

Arborescence attendue :
    results/
      full/
        AG_NEWS/
          score.log
        R8/
          score.log
        full_summary.csv   <- créé automatiquement

Exemple :
    python3 add_full_result.py R8
    python3 add_full_result.py Ohsumed_single --results-dir ./results

Si le dataset existe déjà dans le CSV, sa ligne est remplacée.
"""

import argparse
import csv
import re
import sys
import tempfile
from pathlib import Path


# Accepte notamment : "Accuracy: 0.95", "accuracy = 95.0%",
# "Test accuracy: 0.95" ou "acc: 0.95".
ACCURACY_RE = re.compile(
    r"\b(?:test[\s_-]*)?(?:accuracy|acc)\b(?:\s+is)?\s*[:=]\s*"
    r"([0-9]+(?:[.,][0-9]+)?\s*%?)",
    re.IGNORECASE,
)


def extract_accuracy(log_path: Path) -> float:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    matches = ACCURACY_RE.findall(text)

    if not matches:
        # Affiche quelques lignes contenant potentiellement des métriques
        # pour faciliter l'adaptation si le format du dépôt est différent.
        candidates = [
            line.strip()
            for line in text.splitlines()
            if re.search(r"accur|score|f1|precision|recall", line, re.IGNORECASE)
        ]
        details = "\n".join(f"  {line}" for line in candidates[-10:])
        raise ValueError(
            f"Aucune accuracy reconnue dans {log_path}."
            + (f"\nLignes de métriques détectées :\n{details}" if details else "")
        )

    # En cas de plusieurs affichages, le dernier correspond au résultat final.
    raw_value = matches[-1].strip().replace(",", ".")
    is_percent = raw_value.endswith("%")
    value = float(raw_value.rstrip("%").strip())

    if is_percent:
        value /= 100.0

    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"Accuracy inattendue ({matches[-1]!r}) dans {log_path}. "
            "Le script attend une valeur entre 0 et 1, ou un pourcentage."
        )

    return value


def update_csv(csv_path: Path, dataset: str, accuracy: float, log_path: Path) -> None:
    fieldnames = ["dataset", "accuracy", "score_log"]
    rows = []

    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames and not set(fieldnames).issubset(reader.fieldnames):
                raise ValueError(
                    f"Colonnes inattendues dans {csv_path}: {reader.fieldnames}. "
                    f"Colonnes attendues : {fieldnames}"
                )
            rows = list(reader)

    new_row = {
        "dataset": dataset,
        "accuracy": f"{accuracy:.8f}",
        "score_log": str(log_path),
    }

    # Remplace la ligne existante du dataset, sans créer de doublon.
    rows = [row for row in rows if row.get("dataset") != dataset]
    rows.append(new_row)
    rows.sort(key=lambda row: row.get("dataset", "").lower())

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Écriture atomique pour éviter de laisser un CSV partiellement écrit.
    with tempfile.NamedTemporaryFile(
        "w",
        newline="",
        encoding="utf-8",
        dir=csv_path.parent,
        delete=False,
    ) as tmp_file:
        writer = csv.DictWriter(tmp_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        temporary_path = Path(tmp_file.name)

    temporary_path.replace(csv_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ajoute l'accuracy full d'un dataset au CSV récapitulatif."
    )
    parser.add_argument(
        "dataset",
        help="Nom du dossier de résultats, par exemple R8 ou Ohsumed_single.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Dossier racine des résultats (défaut : ./results).",
    )
    args = parser.parse_args()

    dataset_dir = args.results_dir / "full" / args.dataset
    log_path = dataset_dir / "score.log"
    csv_path = args.results_dir / "full" / "full_summary.csv"

    if not log_path.is_file():
        print(f"Erreur : fichier introuvable : {log_path}", file=sys.stderr)
        return 1

    try:
        accuracy = extract_accuracy(log_path)
        update_csv(csv_path, args.dataset, accuracy, log_path)
    except (OSError, ValueError, csv.Error) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1

    print(f"Dataset  : {args.dataset}")
    print(f"Accuracy : {accuracy:.4%}")
    print(f"CSV      : {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())