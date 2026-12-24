"""Generate self-contained Colab notebooks from the project's src/ files.

Each notebook writes the src/ files with %%writefile, downloads the public datasets from Zenodo,
and runs one stage of the study. Re-run this script whenever src/ changes.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ["prepare_data.py", "models.py", "train.py", "run_queue.py", "token_stats.py", "bench.py", "explain.py",
       "analyze.py"]


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def setup_cells():
    cells = [
        md("## Setup\nRuntime → Change runtime type → **T4 GPU**. Results and checkpoints are written under "
           "`PROJECT`; mount Google Drive so they survive disconnects."),
        code("!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
             "!pip -q install -U transformers sentencepiece captum indic-transliteration ftfy scikit-learn"),
        md("IndicBERT v3 is a gated model: accept its terms on https://huggingface.co/ai4bharat/IndicBERT-v3-270M, "
           "then log in here with a read token."),
        code("from huggingface_hub import notebook_login\nnotebook_login()"),
        code("import os\n"
             "USE_DRIVE = True\n"
             "if USE_DRIVE:\n"
             "    from google.colab import drive\n"
             "    drive.mount('/content/drive')\n"
             "    PROJECT = '/content/drive/MyDrive/del-aat-byte-vs-subword'\n"
             "else:\n"
             "    PROJECT = '/content/del-aat-byte-vs-subword'\n"
             "os.makedirs(PROJECT + '/src', exist_ok=True)\n"
             "%cd $PROJECT"),
        md("### Source files (identical to the repository's `src/`)"),
    ]
    for f in SRC:
        cells.append(code(f"%%writefile src/{f}\n" + (ROOT / "src" / f).read_text(encoding="utf-8")))
    cells += [
        md("### Data: SemEval-2020 Task 9 SentiMix (Zenodo 3974927) and DravidianCodeMix (Zenodo 4750858)"),
        code("import os\n"
             "if not os.path.exists('data/processed/hien_train.jsonl'):\n"
             "    !mkdir -p data/raw/sentimix data/raw/dcm\n"
             "    !wget -q -O data/raw/sentimix/semeval2020_task9.zip 'https://zenodo.org/api/records/3974927/files/Semeval_2020_task9_data.zip/content'\n"
             "    !wget -q -O data/raw/dcm/DravidianCodeMix-2020.zip 'https://zenodo.org/api/records/4750858/files/DravidianCodeMix-2020.zip/content'\n"
             "    !cd data/raw/sentimix && unzip -q -o semeval2020_task9.zip\n"
             "    !cd data/raw/dcm && unzip -q -o DravidianCodeMix-2020.zip\n"
             "    !python src/prepare_data.py\n"
             "!ls data/processed"),
    ]
    return cells


NOTEBOOKS = {
    "01_setup_and_smoke_test.ipynb": [
        md("# DEL AAT — Topic 13: Byte-Level vs Subword Models for Code-Mixed Text\n"
           "## Notebook 1: setup, data, tokenizers and smoke test\n"
           "Shows how each tokenizer splits the text, then runs 10 training steps per model and reports speed and peak "
           "GPU memory."),
        *setup_cells(),
        md("### How each tokenizer splits the two test sets"),
        code("!mkdir -p results && python src/token_stats.py 2>/dev/null"),
        md("### Smoke test: 10 steps per model"),
        code("import sys; sys.path.insert(0, 'src')\n"
             "from models import MODELS\n"
             "for m in MODELS:\n"
             "    !python src/train.py --model $m --data knen --smoke 10 2>&1 | grep smoke"),
    ],
    "02_comparison.ipynb": [
        md("# Notebook 2: the comparison\n"
           "Two tracks: **encoder-only** (mean pooling + linear layer) and **encoder–decoder** (the model writes the label "
           "as text). Learning-rate search on 30% of D1, then every model × 2 datasets × 3 seeds, then the class-weighting "
           "ablation, speed test, Integrated Gradients and the result tables.\n\n"
           "Finished runs (`runs/<tag>/metrics.json`) are skipped, so the notebook can be stopped and re-run. The full set "
           "takes many hours on a T4; cut `SEEDS` or `MODELS` to run a part of it."),
        *setup_cells(),
        code("!python src/run_queue.py lrsearch | grep DONE"),
        code("!python src/run_queue.py main | grep DONE"),
        code("!python src/run_queue.py ablation | grep DONE"),
        code("!mkdir -p results && python src/token_stats.py && python src/bench.py && python src/explain.py && "
             "python src/analyze.py > /dev/null"),
        code("from IPython.display import Markdown, display\n"
             "display(Markdown(open('results/tables.md', encoding='utf-8').read()))"),
    ],
}

if __name__ == "__main__":
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata = {"accelerator": "GPU", "colab": {"provenance": []},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}}
        nbf.write(nb, ROOT / "notebooks" / name)
        print("wrote", name, len(cells), "cells")
