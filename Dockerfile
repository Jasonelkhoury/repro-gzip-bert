
FROM python:3.9-slim

ENV PYTHONUNBUFFERED=1
ENV NUM_WORKERS=6

# Caches doivent survivre à la suppression du conteneur.
ENV HF_HOME=/workspace/data/.huggingface
ENV HF_DATASETS_CACHE=/workspace/data/.huggingface/datasets
ENV SCIKIT_LEARN_DATA=/workspace/data/.scikit-learn

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    bash \
    curl \
    unzip \
    build-essential \
    patchelf \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Dépôt original NPC-Gzip
RUN git clone --depth 1 \
    https://github.com/bazingagin/npc_gzip.git \
    /workspace/npc_gzip

# Dépendances originales, avec versions compatibles.
RUN pip install --no-cache-dir \
    -r /workspace/npc_gzip/original_codebase/requirements.txt \
    && pip install --no-cache-dir \
       "pyarrow==14.0.1" \
       "fsspec==2023.6.0"

# Vérification de l'environnement Torch/TorchText.
RUN python - <<'PY'
import torch
import torchtext
import torchdata

print("torch:", torch.__version__)
print("torchtext:", torchtext.__version__)
print("torchdata:", torchdata.__version__)

assert torch.__version__.startswith("1.13.1")
assert torchtext.__version__.startswith("0.14.1")
assert torchdata.__version__.startswith("0.5.1")
PY

# Patchs minimaux du code original.
RUN python - <<'PY'
from pathlib import Path
import re

path = Path("/workspace/npc_gzip/original_codebase/main_text.py")
source = path.read_text()

# 1. os est nécessaire pour lire NUM_WORKERS.
if "import os" not in source:
    source = source.replace(
        "from functools import partial",
        "from functools import partial\nimport os",
        1,
    )

# 2. Remplacer les Pool(5) et Pool(6) codés en dur.
source, count = re.subn(
    r"Pool\(\s*[56]\s*\)",
    'Pool(int(os.environ.get("NUM_WORKERS", "6")))',
    source,
)

if count < 2:
    raise RuntimeError(
        f"Patch multiprocessing incomplet : {count} occurrence(s) remplacée(s)."
    )

# 3. AG_NEWS renvoie des DataPipes non indexables.
# Le code NPC-Gzip utilise ensuite dataset[index].
needle = "        dataset_pair = eval(args.dataset)(root=args.data_dir)"

replacement = needle + """
        if args.dataset == "AG_NEWS":
            print("Materializing AG_NEWS IterDataPipes into indexable lists...")
            dataset_pair = (
                list(dataset_pair[0]),
                list(dataset_pair[1]),
            )
            print(
                "AG_NEWS loaded:",
                len(dataset_pair[0]),
                "train /",
                len(dataset_pair[1]),
                "test",
            )
"""

if needle not in source:
    raise RuntimeError(
        "Impossible de trouver le chargement générique des datasets "
        "dans main_text.py. Vérifier la version du dépôt."
    )

source = source.replace(needle, replacement, 1)
path.write_text(source)

print("main_text.py patched successfully")
print("Multiprocessing occurrences patched:", count)
print("AG_NEWS materialization patch applied")
PY

# Vérifie que les imports fonctionnent après les patchs.
RUN cd /workspace/npc_gzip/original_codebase \
    && python -c "import main_text; print('NPC-Gzip import OK')"

COPY prepare_datasets.py /workspace/prepare_datasets.py
COPY run_repro.sh /workspace/run_repro.sh

RUN sed -i 's/\r$//' /workspace/run_repro.sh \
    && chmod +x /workspace/run_repro.sh

WORKDIR /workspace

ENTRYPOINT ["/bin/bash", "/workspace/run_repro.sh"]
