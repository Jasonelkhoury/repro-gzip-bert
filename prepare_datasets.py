#!/usr/bin/env python3
"""Prepare the local datasets used by the original NPC-Gzip loaders.

KINNEWS/KIRNEWS are loaded directly by NPC-Gzip from Hugging Face using the
original configs (kinnews_cleaned / kirnews_cleaned). This script preloads and
validates those exact configs so that the later experiment uses the same cache.
"""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Optional

from datasets import load_dataset
from torchtext import datasets as tt_datasets

DATA = Path("/workspace/data")
RAW = DATA / "raw"

TEXTGCN_REPO = RAW / "text_gcn"
DENGUE_DIR = RAW / "dengue"

KINNEWS_REPO = "andreniyongabo/kinnews_kirnews"
DENGUE_URL = (
    "https://huggingface.co/datasets/jcblaise/dengue_filipino/"
    "resolve/main/dengue_raw.zip"
)
DENGUE_SHA256 = "928f7072dec6830c2f18aabc490aec886253e76cf764e06395e7ca66c4a17c4c"

EXPECTED_LOCAL = {
    "R8": (5485, 2189, 8),
    "R52": (6532, 2568, 52),
    "Ohsumed": (3357, 4043, 23),
}

EXPECTED_KINNEWS = {
    "kinnews_cleaned": (17014, 4254),
    "kirnews_cleaned": (3689, 923),
}

EXPECTED_DENGUE_RAW = {"train": 4015, "test": 500}
EXPECTED_DENGUE_EFFECTIVE = {"train": 3181, "test": 346}
EXPECTED_DENGUE_HEADER = [
    "text", "absent", "dengue", "health", "mosquito", "sick"
]

LARGE_DATASETS_CONFIG = {
    "DBpedia": {
        "env_var": "DBPEDIA_TEST_SAMPLES",
        "default_samples": 1500,
        "loader": tt_datasets.DBpedia,
    },
    "SogouNews": {
        "env_var": "SOGOU_TEST_SAMPLES",
        "default_samples": 1500,
        "loader": tt_datasets.SogouNews,
    },
    "YahooAnswers": {
        "env_var": "YAHOO_TEST_SAMPLES",
        "default_samples": 1000,
        "loader": tt_datasets.YahooAnswers,
    },
}

HF_LARGE_DATASETS = {
    "DBpedia": {
        "repo": "fancyzhx/dbpedia_14",
        "text_fields": ["title", "content"],
        "label_field": "label",
    },
    "SogouNews": {
        "repo": "community-datasets/sogou_news",
        "text_fields": ["title", "content"],
        "label_field": "label",
    },
    "YahooAnswers": {
        "repo": "community-datasets/yahoo_answers_topics",
        "text_fields": ["question_title", "question_content", "best_answer"],
        "label_field": "topic",
    },
}


def clone_if_missing(url, destination):
    if (destination / ".git").exists():
        print(f"Repository already cloned: {destination}")
        return

    if destination.exists():
        shutil.rmtree(destination)

    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", url, str(destination)], check=True)


def find_file(root, filename):
    matches = [
        path for path in root.rglob("*")
        if path.is_file() and path.name.lower() == filename.lower()
    ]
    if not matches:
        raise FileNotFoundError(f"Fichier {filename} introuvable dans {root}")

    matches.sort(
        key=lambda p: (
            "data" not in [part.lower() for part in p.parts],
            len(p.parts),
        )
    )
    return matches[0]


def parse_textgcn_dataset(name):
    """Read the original TextGCN metadata/corpus without changing its splits."""
    metadata_path = find_file(TEXTGCN_REPO, f"{name}.txt")
    train, test = [], []

    if name.lower() == "ohsumed":
        lines = metadata_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()

        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) != 3:
                raise ValueError(
                    f"{metadata_path}:{line_number}: "
                    f"3 champs attendus, reçu {len(parts)} : {line!r}"
                )

            relative_path, split, label = parts
            document_path = TEXTGCN_REPO / relative_path
            if not document_path.is_file():
                raise FileNotFoundError(
                    f"Ohsumed document introuvable : {document_path}"
                )

            text = document_path.read_text(
                encoding="utf-8", errors="replace"
            ).strip()
            row = (label, text)

            if split in {"train", "training"}:
                train.append(row)
            elif split == "test":
                test.append(row)
            else:
                raise ValueError(
                    f"Ohsumed : split inconnu '{split}' à la ligne {line_number}"
                )

        return train, test

    corpus_candidates = [
        p for p in TEXTGCN_REPO.rglob(f"{name}.txt")
        if p.is_file() and "corpus" in [part.lower() for part in p.parts]
    ]
    if not corpus_candidates:
        raise FileNotFoundError(
            f"Corpus {name}.txt introuvable sous {TEXTGCN_REPO}/corpus"
        )

    corpus_path = corpus_candidates[0]
    documents = corpus_path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines()

    for line_number, line in enumerate(
        metadata_path.read_text(encoding="utf-8", errors="replace").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        parts = line.strip().split("\t")
        if len(parts) != 3:
            raise ValueError(
                f"{metadata_path}:{line_number}: "
                f"3 champs attendus : {line!r}"
            )

        document_id, split, label = parts
        document_id = int(document_id)
        if document_id < 0 or document_id >= len(documents):
            raise IndexError(
                f"{name}: document_id={document_id}, "
                f"mais corpus de {len(documents)} lignes"
            )

        text = documents[document_id].strip()
        row = (label, text)

        if split == "train":
            train.append(row)
        elif split == "test":
            test.append(row)
        else:
            raise ValueError(
                f"{name}: split inconnu {split!r} à la ligne {line_number}"
            )

    return train, test


def write_r8_format(name, train, test):
    """Write the label<TAB>text format expected by NPC-Gzip load_r8()."""
    output = DATA / name
    output.mkdir(parents=True, exist_ok=True)

    for filename, rows in (("train.txt", train), ("test.txt", test)):
        with (output / filename).open("w", encoding="utf-8") as f:
            for label, text in rows:
                # The source corpus is one document per line. A tab is replaced
                # only because the original loader uses tab as its delimiter.
                text = text.replace("\t", " ").replace("\n", " ")
                f.write(f"{label}\t{text}\n")


def write_ohsumed_format(train, test):
    """Write the directory tree expected by load_ohsumed_single()."""
    output = DATA / "Ohsumed"
    output.mkdir(parents=True, exist_ok=True)

    for split_name, rows in (("training", train), ("test", test)):
        split_dir = output / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)

        for index, (label, text) in enumerate(rows):
            class_dir = split_dir / str(label)
            class_dir.mkdir(parents=True, exist_ok=True)
            (class_dir / f"{index:06d}.txt").write_text(
                text, encoding="utf-8"
            )


def validate_local(name, train, test):
    expected_train, expected_test, expected_classes = EXPECTED_LOCAL[name]
    classes = {label for label, _ in train + test}

    print(
        f"[CHECK] {name}: train={len(train)} (attendu {expected_train}), "
        f"test={len(test)} (attendu {expected_test}), "
        f"classes={len(classes)} (attendu {expected_classes})"
    )

    if len(train) != expected_train or len(test) != expected_test:
        raise RuntimeError(
            f"{name}: tailles incorrectes. Vérifier la révision TextGCN."
        )
    if len(classes) != expected_classes:
        raise RuntimeError(
            f"{name}: nombre de classes incorrect : {len(classes)}"
        )


def download_textgcn_datasets():
    clone_if_missing(
        "https://github.com/yao8839836/text_gcn.git",
        TEXTGCN_REPO,
    )

    for name in ("R8", "R52"):
        print(f"\nPreparing {name} from TextGCN")
        train, test = parse_textgcn_dataset(name)
        write_r8_format(name, train, test)
        validate_local(name, train, test)

    print("\nPreparing Ohsumed from TextGCN")
    train, test = parse_textgcn_dataset("ohsumed")
    write_ohsumed_format(train, test)
    validate_local("Ohsumed", train, test)


def validate_kinnews_kirnews():
    """Validate the exact HF configs already used by original data.py."""
    for config, (expected_train, expected_test) in EXPECTED_KINNEWS.items():
        print(f"\nLoading {KINNEWS_REPO} / {config}")
        dataset = load_dataset(KINNEWS_REPO, config)

        actual_train = len(dataset["train"])
        actual_test = len(dataset["test"])
        if (actual_train, actual_test) != (expected_train, expected_test):
            raise RuntimeError(
                f"{config}: train/test={(actual_train, actual_test)}, "
                f"attendu={(expected_train, expected_test)}"
            )

        label_feature = dataset["train"].features["label"]
        label_names = getattr(label_feature, "names", None)
        if not label_names or len(label_names) != 14:
            raise RuntimeError(
                f"{config}: le schéma doit déclarer 14 classes, "
                f"reçu {len(label_names) if label_names else label_names}"
            )

        observed = set(dataset["train"]["label"]) | set(dataset["test"]["label"])
        missing = sorted(set(range(len(label_names))) - observed)

        print(
            f"[CHECK] {config}: train={actual_train}, test={actual_test}, "
            f"classes déclarées={len(label_names)}, "
            f"classes présentes dans les splits={len(observed)}"
        )
        print(f"[CHECK] Labels déclarés: {label_names}")
        if missing:
            missing_names = [label_names[i] for i in missing]
            print(
                "[WARN] Labels absents des exemples train+test de cette "
                f"configuration: {missing_names}. "
                "On conserve les données telles quelles."
            )


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dengue(train_csv, test_csv):
    for split, path in (("train", train_csv), ("test", test_csv)):
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header != EXPECTED_DENGUE_HEADER:
                raise RuntimeError(
                    f"{path}: en-tête inattendu {header!r}; "
                    f"attendu {EXPECTED_DENGUE_HEADER!r}"
                )

            raw_count = 0
            effective_count = 0
            first_positive_counts = Counter()

            for line_number, row in enumerate(reader, start=2):
                if len(row) != 6:
                    raise RuntimeError(
                        f"{path}, ligne {line_number}: 6 colonnes attendues, "
                        f"reçu {len(row)}"
                    )
                raw_count += 1

                # Reproduit exactement load_filipino() :
                # première étiquette positive uniquement; lignes sans
                # étiquette positive ignorées.
                for i, value in enumerate(row[1:6]):
                    if value == "1":
                        effective_count += 1
                        first_positive_counts[i] += 1
                        break

        expected_raw = EXPECTED_DENGUE_RAW[split]
        expected_effective = EXPECTED_DENGUE_EFFECTIVE[split]
        print(
            f"[CHECK] Dengue {split}: raw={raw_count}, "
            f"NPC-Gzip effective={effective_count}, "
            f"classes sélectionnées={dict(first_positive_counts)}"
        )

        if raw_count != expected_raw:
            raise RuntimeError(
                f"Dengue {split}: {raw_count} lignes brutes, "
                f"{expected_raw} attendues"
            )
        if effective_count != expected_effective:
            raise RuntimeError(
                f"Dengue {split}: {effective_count} exemples après le "
                f"chargeur original, {expected_effective} attendus"
            )


def download_dengue():
    output = DATA / "filipino"
    output.mkdir(parents=True, exist_ok=True)
    train_csv = output / "train.csv"
    test_csv = output / "test.csv"

    # Always reconstruct the CSVs from the checksum-verified archive. This
    # prevents stale CSV files from a previous dataset revision being reused.
    DENGUE_DIR.mkdir(parents=True, exist_ok=True)
    archive = DENGUE_DIR / "dengue_raw.zip"

    if not archive.exists():
        print("Downloading Dengue Filipino archive from Hugging Face...")
        urllib.request.urlretrieve(DENGUE_URL, archive)

    actual_hash = sha256_file(archive)
    if actual_hash != DENGUE_SHA256:
        raise RuntimeError(
            "SHA-256 incorrect pour dengue_raw.zip: "
            f"{actual_hash} (attendu {DENGUE_SHA256})"
        )
    print(f"[CHECK] Dengue archive SHA-256: {actual_hash}")

    extracted = DENGUE_DIR / "extracted"
    if extracted.exists():
        shutil.rmtree(extracted)
    extracted.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive) as z:
        z.extractall(extracted)

    train_candidates = list(extracted.rglob("train.csv"))
    test_candidates = list(extracted.rglob("test.csv"))
    if not train_candidates or not test_candidates:
        raise FileNotFoundError(
            "train.csv ou test.csv introuvable dans dengue_raw.zip"
        )

    train_candidates.sort(
        key=lambda p: ("dengue" not in str(p).lower(), len(str(p)))
    )
    test_candidates.sort(
        key=lambda p: ("dengue" not in str(p).lower(), len(str(p)))
    )

    shutil.copy2(train_candidates[0], train_csv)
    shutil.copy2(test_candidates[0], test_csv)
    validate_dengue(train_csv, test_csv)


def _write_split_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        for label, text in rows:
            clean_label = str(label).replace("\t", " ").replace("\n", " ").replace("\r", " ")
            clean_text = str(text).replace("\t", " ").replace("\n", " ").replace("\r", " ")
            f.write(f"{clean_label}\t{clean_text}\n")


def prepare_large_subset(dataset_name: str, offset: int = 0, limit: Optional[int] = None):
    """Materialize full train split + a slice [offset : offset+limit] of test split.

    Note: If main_text.py calls torchtext.datasets.<Name>(root=data_dir) directly,
    verify how your local torchtext version reads from `root` (or point a custom
    data_dir if needed). This writes explicit train/test TSVs and metadata so
    chunked runs are traceable and reproducible.
    """
    if dataset_name not in LARGE_DATASETS_CONFIG:
        raise ValueError(f"Dataset non supporté : {dataset_name}")

    cfg = LARGE_DATASETS_CONFIG[dataset_name]
    target_total = int(os.environ.get(cfg["env_var"], str(cfg["default_samples"])))
    effective_limit = target_total if limit is None else min(limit, max(0, target_total - offset))

    if effective_limit <= 0:
        raise ValueError(
            f"{dataset_name}: tranche invalide (offset={offset}, limit={limit}, target_total={target_total})"
        )

    subset_dir = DATA / dataset_name / f"offset_{offset}_n_{effective_limit}"
    meta_path = subset_dir / "meta.json"

    if meta_path.exists():
        print(f"[SKIP] Sous-ensemble déjà préparé : {subset_dir}")
        return subset_dir

    DATA.mkdir(parents=True, exist_ok=True)
    print(f"[LOAD] Chargement complet de {dataset_name} via torchtext...")
    train_pipe, test_pipe = cfg["loader"](root=str(DATA))

    train_rows = list(train_pipe)
    test_all = list(test_pipe)

    end_idx = min(offset + effective_limit, len(test_all))
    test_slice = test_all[offset:end_idx]

    if not test_slice:
        raise RuntimeError(f"{dataset_name}: aucun échantillon de test dans [{offset}:{end_idx}]")

    _write_split_tsv(subset_dir / "train.tsv", train_rows)
    _write_split_tsv(subset_dir / "test.tsv", test_slice)

    meta = {
        "dataset": dataset_name,
        "train_total": len(train_rows),
        "test_total_original": len(test_all),
        "target_test_samples": target_total,
        "offset": offset,
        "end": end_idx,
        "slice_count": len(test_slice),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[READY] {dataset_name}: train={len(train_rows)}, "
        f"test_slice=[{offset}:{end_idx}] ({len(test_slice)} lignes) -> {subset_dir}"
    )
    return subset_dir


def _format_hf_row(row: dict, text_fields: list, label_field: str):
    label = row.get(label_field)
    parts = [str(row[f]).strip() for f in text_fields if f in row and row[f]]
    text = " ".join(parts).replace("\r", " ").replace("\n", " ").strip()
    return label, text


def prepare_hf_large_datasets():
    """Download DBpedia, SogouNews and YahooAnswers from Hugging Face and write local train.txt / test.txt."""
    for name, cfg in HF_LARGE_DATASETS.items():
        out_dir = DATA / "hf_custom" / name
        train_out = out_dir / "train.txt"
        test_out = out_dir / "test.txt"

        if train_out.exists() and test_out.exists():
            print(f"[SKIP] {name} déjà exporté dans {out_dir}")
            continue

        print(f"\nDownloading {cfg['repo']} from Hugging Face for {name}...")
        ds = load_dataset(cfg["repo"])
        out_dir.mkdir(parents=True, exist_ok=True)

        for split_name, dst_path in (("train", train_out), ("test", test_out)):
            if split_name not in ds:
                raise RuntimeError(f"{cfg['repo']}: split '{split_name}' introuvable.")
            with dst_path.open("w", encoding="utf-8", newline="") as f:
                for row in ds[split_name]:
                    label, text = _format_hf_row(row, cfg["text_fields"], cfg["label_field"])
                    clean_label = str(label).replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
                    clean_text = str(text).replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
                    f.write(f"{clean_label}\t{clean_text}\n")

        print(f"[CHECK] {name} exporté vers {out_dir}")


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    download_textgcn_datasets()
    validate_kinnews_kirnews()
    download_dengue()
    prepare_hf_large_datasets()

    print("\nAll local/Hugging Face datasets prepared and validated.")


if __name__ == "__main__":
    main()