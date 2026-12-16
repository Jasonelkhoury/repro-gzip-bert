FROM python:3.9-slim

# Disable standard output buffering to view logs in Docker
ENV PYTHONUNBUFFERED=1 

ENV NUM_WORKERS=12

# Caches must survive container removal
ENV HF_HOME=/workspace/data/.huggingface
ENV HF_DATASETS_CACHE=/workspace/data/.huggingface/datasets
ENV SCIKIT_LEARN_DATA=/workspace/data/.scikit-learn

# Test sample counts per dataset (0 = full test split)
ENV DBPEDIA_TEST_SAMPLES=1500
ENV SOGOU_TEST_SAMPLES=1500
ENV YAHOO_TEST_SAMPLES=1000

# Optional chunking settings (e.g : 500 per chunk)
ENV TEST_CHUNK_SIZE=500
ENV TEST_OFFSET=0
ENV SEED=42

# Install required system packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    bash \
    curl \
    unzip \
    build-essential \
    patchelf \
    && rm -rf /var/lib/apt/lists/*


WORKDIR /workspace
# Original NPC-Gzip repository
RUN git clone --depth 1 \
    https://github.com/bazingagin/npc_gzip.git \
    /workspace/npc_gzip

# Original dependencies with compatible versions
RUN pip install --no-cache-dir \
    -r /workspace/npc_gzip/original_codebase/requirements.txt \
    && pip install --no-cache-dir \
       "pyarrow==14.0.1" \
       "fsspec==2023.6.0"

# Verify Torch/TorchText/TorchData versions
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

# Modification on source code
RUN python - <<'PY'
from pathlib import Path
import re

path = Path("/workspace/npc_gzip/original_codebase/main_text.py")
source = path.read_text()

# 1. os is required to read NUM_WORKERS
if "import os" not in source:
    source = source.replace(
        "from functools import partial",
        "from functools import partial\nimport os",
        1,
    )

# 2. Replace hardcoded Pool(5) and Pool(6)
source, count = re.subn(
    r"Pool\(\s*[56]\s*\)",
    'Pool(int(os.environ.get("NUM_WORKERS", "6")))',
    source,
)

if count < 2:
    raise RuntimeError(
        f"Patch multiprocessing incomplet : {count} occurrence(s) remplacée(s)."
    )

# 3. AG_NEWS returns DataPipes not indexable
# But then the code uses dataset[index].
needle = "        dataset_pair = eval(args.dataset)(root=args.data_dir)"

replacement = needle + """
        if args.dataset in ("AG_NEWS", "DBpedia", "SogouNews", "YahooAnswers"):
            print(f"Materializing {args.dataset} IterDataPipes into indexable lists...")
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
        "Could not find generic dataset loading "
        "in main_text.py. Check repository version."
    )

source = source.replace(needle, replacement, 1)
path.write_text(source)

print("main_text.py patched successfully")
print("Multiprocessing occurrences patched:", count)
print("AG_NEWS materialization patch applied")
PY

RUN python - <<'PY'
from pathlib import Path

path = Path("/workspace/npc_gzip/original_codebase/data.py")
source = path.read_text(encoding="utf-8")

old = "select_text = np.array(label2text[c])[select_idx]"
new = "select_text = [label2text[c][int(i)] for i in select_idx]"

assert old in source, "The ligne np.array(label2text[c])[select_idx] cannot be found in data.py"
source = source.replace(old, new)
path.write_text(source, encoding="utf-8")
print("data.py modified in success (indexation by list instead of np.array).")
PY

# Verify that imports work after modifications
RUN cd /workspace/npc_gzip/original_codebase \
    && python -c "import main_text; print('NPC-Gzip import OK')"

# Copy of scripts in the container
COPY prepare_datasets.py /workspace/prepare_datasets.py
COPY run_repro.sh /workspace/run_repro.sh

RUN sed -i 's/\r$//' /workspace/run_repro.sh \
    && chmod +x /workspace/run_repro.sh

WORKDIR /workspace

ENTRYPOINT ["/bin/bash", "/workspace/run_repro.sh"]
