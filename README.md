# 🔬 Histopathologic Cancer Detection

[![CI](https://github.com/MooseML/Histopathologic-Cancer-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/MooseML/Histopathologic-Cancer-Detection/actions/workflows/ci.yml)
[![Kaggle](https://img.shields.io/badge/Kaggle-Histopathologic%20Cancer%20Detection-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/histopathologic-cancer-detection)
[![Weights](https://img.shields.io/badge/🤗%20Hugging%20Face-weights-FFD21E)](https://huggingface.co/MooseML/EfficientNet-Cancer-Detection)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-FF6F00?logo=tensorflow&logoColor=white)

Finds metastatic tumor tissue in small patches of lymph node scans, for Kaggle's [Histopathologic Cancer Detection](https://www.kaggle.com/competitions/histopathologic-cancer-detection) competition. It compares a fine-tuned EfficientNetV2S with a version that adds **self-attention**, and looks at **which tumors the models miss on slides they have never seen**.

| EfficientNetV2S + Self-Attention with TTA | ROC AUC |
|---|---|
| **Private leaderboard** (late submission) | **0.9680** |
| Public leaderboard | 0.9647 |

![Tiles the model got right and wrong, with its predicted tumor probability](assets/pcam_examples.png)

*Randomly chosen tiles from the PCam test split with the tumor probability predicted by the published attention model. The label only describes the center square.*

## How It Works

```mermaid
flowchart LR
    A[96 × 96 tile] --> B[Macenko stain<br/>normalization]
    B --> C[Augmentation and<br/>90 × 90 crop]
    C --> D[EfficientNetV2S<br/>3 × 3 feature map]
    D --> E[Average pooling<br/>and dense head]
    D --> F[Self-attention over<br/>the 9 positions]
    F --> G[Dense head]
    E --> H[Tumor probability]
    G --> H
```

1. **Stain normalization.** Labs stain tissue differently, so each tile's hematoxylin and eosin are re-expressed in the colors of one reference tile.
2. **Augmentation.** Rotations, shifts, flips, hue and brightness changes, a mild elastic warp and noise.
3. **EfficientNetV2S.** Pretrained on ImageNet and fine-tuned with SGD and a one-cycle learning rate.
4. **Self-attention.** One 8-head attention layer on top of the trained CNN lets each region of the tile use information from the others. It is trained with AdamW while the CNN is unfrozen in stages.
5. **Test-time augmentation (TTA).** The final prediction averages 30 augmented copies of each tile.

**Validation.** Tiles from one slide look alike, so a random split over tiles overstates accuracy. `src/split.py` holds out whole slides, because the competition's test tiles also come from slides that aren't in the training data.

## Results

![Leaderboard AUC of each model](assets/leaderboard_scores.png)

The attention model beats the baseline by 0.013 and TTA adds another 0.007. Blending the models adds almost nothing. The attention model was also trained for 34 more epochs than the baseline, so the gain can't be credited to attention alone.

<details>
<summary><b>Full score table</b></summary>

| Model | Private | Public |
|---|---|---|
| EfficientNetV2S | 0.9477 | 0.9384 |
| EfficientNetV2S + Self-Attention | 0.9610 | 0.9565 |
| EfficientNetV2S + Self-Attention with TTA | 0.9680 | 0.9647 |
| Equal-weight blend | 0.9655 | 0.9597 |
| Hand-weighted blend | 0.9680 | 0.9633 |
| Optuna-weighted blend | **0.9681** | 0.9643 |

Late submissions from the [notebook's](notebooks/histopathologic_cancer_detection.ipynb) August 2025 run, also in [`results/kaggle_scores.csv`](results/kaggle_scores.csv).

</details>

### What the models miss

The leaderboard only reports AUC. For a closer look, `python -m src.evaluate` scores the [published weights](https://huggingface.co/MooseML/EfficientNet-Cancer-Detection) on PCam's own test split, which comes from 129 slides that weren't used in training:

| Published model | AUC | Tumor tiles found | Normal tiles cleared |
|---|---|---|---|
| EfficientNetV2S | 0.9344 | 53.2% | 98.8% |
| EfficientNetV2S + Self-Attention | **0.9493** | **68.1%** | 98.1% |

*32,768 tiles, with a cutoff of 0.5. These weights are from an earlier run than the leaderboard table.*

- **Both models are cautious.** They rarely raise a false alarm, but miss many tumor tiles. A lower cutoff would find more tumors at the cost of more false alarms.
- **The misses depend on the slide.** Of the 49 slides with tumor, the attention model misses under 10% of tumor tiles on 12 and over half on 10. New slides can look quite different from the ones it learned from.

## Getting Started

### 1. Install

```bash
git clone https://github.com/MooseML/Histopathologic-Cancer-Detection.git
cd Histopathologic-Cancer-Detection

python3.9 -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Scoring and prediction run on a CPU. On an Apple Silicon Mac, use an ARM build of Python, because TensorFlow won't start under an Intel one. Training needs Linux and an NVIDIA GPU with CUDA 11.8. The dev container in [`.devcontainer`](.devcontainer) has those libraries: put your Kaggle token in `~/.kaggle` first, then choose *Reopen in Container* in VS Code.

### 2. Try the published weights

```bash
python -m src.evaluate
```

This needs no Kaggle account. It downloads the weights from [Hugging Face](https://huggingface.co/MooseML/EfficientNet-Cancer-Detection) (0.5 GB) and the open PCam test split (0.8 GB), and reproduces the PCam table above in about 10 minutes on a laptop.

### 3. Download the competition data

> [!IMPORTANT]
> **The competition data is not included.** Kaggle's rules don't allow it to be redistributed, so you need to download your own copy.

1. Sign in to Kaggle and accept the [competition rules](https://www.kaggle.com/competitions/histopathologic-cancer-detection/rules).
2. Set up a [Kaggle API token](https://www.kaggle.com/docs/api).
3. From the repo root, run:

```bash
python -m src.data
```

This needs about 15 GB of free space while it unpacks. It also fetches a [community file](https://www.kaggle.com/datasets/tywangty/histopathologiccancerwsi) that lists which slide each training tile came from. To download by hand instead, unzip the files from the [data page](https://www.kaggle.com/competitions/histopathologic-cancer-detection/data) into `data/`.

### 4. Run

**Predict** with the published weights and write `submission.csv`:

```bash
python -m src.predict --model hybrid
```

**Train** both models on a slide-level split:

```bash
python -m src.stain                          # normalize every tile once
python -m src.train --limit 500 --epochs 1   # quick check that everything works
python -m src.train                          # full run
```

**Walk through the original run** in [the notebook](notebooks/histopathologic_cancer_detection.ipynb). Its paths match the dev container.

**Tests:**

```bash
pip install -r requirements-dev.txt
pytest
```

## Project Structure

```
notebooks/       Walkthrough of the August 2025 training run, with outputs
src/             Data download, stain normalization, split, models, training and scoring
tests/           Input range, slide leakage, saved models and submission format
results/         Kaggle and PCam scores
assets/          README figures
.devcontainer/   GPU development environment
data/            Competition files (download them yourself)
```

## About the Metric

Submissions are scored with the **area under the ROC curve**: the chance that a random tumor tile gets a higher score than a random normal one. It measures ranking only. A model can have a high AUC and still miss many tumors at a fixed cutoff, which is why the PCam table above also counts the tumor tiles found and the normal tiles cleared.

## Limitations

- **This is a learning project, not a medical device.** Don't use it for diagnosis.
- The leaderboard scores come from the notebook's run, which split its validation data by tile and standardized its inputs before EfficientNetV2S rescaled them again. `src/` holds out whole slides and passes the 0–255 values the network expects. It has not been trained at full scale yet, so it has no leaderboard score of its own.
- The published weights are from an earlier run in February 2025, not the one behind the leaderboard table. They scored 0.9359 (EfficientNetV2S) and 0.9507 (with attention) on the private leaderboard.
- Each score is from a single training run, so small differences between models may be noise.
- The slide list covers 88% of the training tiles. `src/split.py` leaves the rest out, because they could leak between training and validation.

---

Feel free to reuse or adapt this for your own work, and open an issue if you have questions. Code is under the [MIT License](LICENSE). Example tiles are from [PCam](https://github.com/basveeling/pcam) (Veeling et al., 2018), derived from the Camelyon16 challenge.
