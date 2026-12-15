"""Generate self-contained Colab notebooks from the project's src/ files.

Each notebook writes the src/ files with %%writefile, downloads the public datasets from Zenodo,
and runs one stage of the study. Re-run this script whenever src/ changes.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ["prepare_data.py", "noise.py", "models.py", "make_noisy_tests.py", "train.py", "run_queue.py",
       "analyze.py", "explain.py"]


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def setup_cells():
    cells = [
        md("## Setup\nRuntime → Change runtime type → **T4 GPU**. Results and checkpoints are written under "
           "`PROJECT`; mount Google Drive so they survive disconnects."),
        code("!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
             "!pip -q install transformers captum indic-transliteration ftfy scikit-learn matplotlib"),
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
             "    !python src/make_noisy_tests.py\n"
             "!ls data/processed data/noisy | head -40"),
    ]
    return cells


NOTEBOOKS = {
    "01_setup_and_smoke_test.ipynb": [
        md("# DEL AAT — Topic 13: Byte-Level vs Subword Models for Noisy, Code-Mixed Text\n"
           "## Notebook 1: setup, data, noise generator and smoke test (Review 1)\n"
           "Loads each pre-trained model, runs **one training step** on each dataset and reports peak GPU memory."),
        *setup_cells(),
        md("### Noise generator demo"),
        code("import sys; sys.path.insert(0, 'src')\n"
             "from noise import corrupt, ALL_FAMILIES\n"
             "s = '@user yaar tum bahut acha kaam kar rahe ho , thanks for the great video bhai'\n"
             "for f in ALL_FAMILIES:\n"
             "    print(f'{f:4s}', corrupt(s, f, 0.3, seed=0))"),
        md("### Smoke test: one step per model × dataset"),
        code("for m in ['xlmr', 'muril', 'indicbert2', 'canine', 'byt5']:\n"
             "    for d in ['hien', 'knen']:\n"
             "        !python src/train.py --model $m --data $d --smoke 2>&1 | grep smoke"),
    ],
    "02_baseline.ipynb": [
        md("# Notebook 2: learning-rate search and baselines (Review 2)\n"
           "Small documented LR grid on 30% of D1 (2 epochs), then all 5 models × 2 datasets × 3 seeds with the "
           "selected LR. Runs are resumable: finished runs (`runs/<tag>/metrics.json`) are skipped.\n\n"
           "On a T4 the full baseline set takes several hours; restrict `MODELS` in `src/run_queue.py` to run a subset."),
        *setup_cells(),
        code("!python src/run_queue.py lrsearch && tail -n 40 runs/queue_lrsearch.log"),
        code("!python src/run_queue.py baseline; tail -n 20 runs/queue_baseline.log"),
        code("!python src/analyze.py"),
        code("from IPython.display import Image, Markdown, display\n"
             "display(Markdown(open('results/tables.md', encoding='utf-8').read()))\n"
             "display(Image('results/fig_degradation_base.png'))"),
    ],
    "03_naft_and_ablations.ipynb": [
        md("# Notebook 3: proposed method — noise-aware fine-tuning (NAFT) — and ablations (Review 3)\n"
           "NAFT corrupts each training example with probability q = 0.5 using a random noise family at rate "
           "p ~ U(0, 0.3). Ablations: q ∈ {0.25, 0.75}, held-out noise family, class weighting on D2. "
           "Then Integrated Gradients explainability on the seed-1 checkpoints.\n\n"
           "**Run Notebook 2 first with the same Drive folder:** NAFT reuses its learning-rate search, and the "
           "comparison tables need the baseline runs."),
        *setup_cells(),
        code("!python src/run_queue.py naft; tail -n 20 runs/queue_naft.log"),
        code("!python src/run_queue.py ablation; tail -n 20 runs/queue_ablation.log"),
        code("!python src/analyze.py"),
        code("!python src/explain.py --data hien --cond base --n 200\n"
             "!python src/explain.py --data hien --cond naft0.5 --n 200"),
        code("from IPython.display import Image, Markdown, display\n"
             "display(Markdown(open('results/tables.md', encoding='utf-8').read()))\n"
             "display(Image('results/fig_degradation_naft0.5.png'))"),
        code("import json\n"
             "for c in ['base', 'naft0.5']:\n"
             "    s = json.load(open(f'results/explain_hien_{c}.json', encoding='utf-8'))['summary']\n"
             "    for m, v in s.items():\n"
             "        print(f\"{c:8s} {v['model']:13s} attribution on corrupted words {100*v['corrupted_attr_share']:.1f}% \"\n"
             "              f\"(ratio {v['attr_ratio']:.2f}), flip rate {100*v['flip_rate']:.1f}%\")"),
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
