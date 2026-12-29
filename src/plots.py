"""
Draw the README figures.

    python -m src.plots     # run python -m src.evaluate first
"""
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ASSETS_DIR, DATA_DIR, RESULTS_DIR, SEED

PRIVATE, PUBLIC = '#257de0', '#f47230'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
CHARTED = {
    'EfficientNetV2S': 'EfficientNetV2S',
    'EfficientNetV2S + Self-Attention': '+ Self-Attention',
    'EfficientNetV2S + Self-Attention with TTA': '+ Self-Attention, TTA',
    'Optuna-weighted blend': 'Blend',
}


def leaderboard_chart(scores, out):
    """Private and public leaderboard AUC for each model of the August 2025 run"""
    rows = scores[scores['submitted'] == '2025-08-28'].set_index('model').loc[list(CHARTED)]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.1), dpi=200)
    ax.hlines(y, rows['public_auc'], rows['private_auc'], color=GRID, linewidth=2, zorder=1)
    for column, color, label, offset, align in (('public_auc', PUBLIC, 'Public leaderboard', -8, 'right'),
                                                ('private_auc', PRIVATE, 'Private leaderboard', 8, 'left')):
        ax.scatter(rows[column], y, s=70, color=color, edgecolor='white', linewidth=1.5, label=label, zorder=2)
        for value, height in zip(rows[column], y):
            ax.annotate(f'{value:.4f}', (value, height), (offset, 0), textcoords='offset points', ha=align,
                        va='center', fontsize=9, color=INK)
    ax.set_yticks(y, CHARTED.values(), fontsize=10, color=INK)
    ax.set_xlim(0.932, 0.974)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel('ROC AUC', fontsize=9, color=MUTED)
    ax.tick_params(axis='x', labelsize=9, colors=MUTED, length=0)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=9, labelcolor=INK,
              handletextpad=0.3)
    fig.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def error_examples(tiles, labels, probabilities, out, per_group=4, seed=SEED):
    """Randomly chosen tiles from each kind of right and wrong answer, with the predicted tumor probability"""
    tumor, flagged = labels == 1, probabilities >= 0.5
    groups = {'Tumor, found': tumor & flagged, 'Tumor, missed': tumor & ~flagged,
              'Normal, cleared': ~tumor & ~flagged, 'Normal, false alarm': ~tumor & flagged}
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 2 * per_group, figsize=(11, 3.45), dpi=140)
    fig.subplots_adjust(wspace=0.06, hspace=0.42, left=0.01, right=0.99, top=0.88, bottom=0.07)
    for g, (title, members) in enumerate(groups.items()):
        row, start = divmod(g, 2)
        block = axes[row, start * per_group:(start + 1) * per_group]
        for ax, i in zip(block, rng.choice(np.flatnonzero(members), per_group, replace=False)):
            ax.imshow(tiles[int(i)])
            for color, width in ((INK, 2.6), ('white', 1.4)):   # dark edge, so the box also shows on white tissue
                ax.add_patch(plt.Rectangle((31.5, 31.5), 32, 32, fill=False, edgecolor=color, linewidth=width))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            ax.set_xlabel(f'{probabilities[i]:.2f}', fontsize=9, color=MUTED, labelpad=3)
        block[0].set_title(title, loc='left', fontsize=11, color=INK, fontweight='semibold')
        for ax in block:   # a small gap between the two halves of the figure
            box = ax.get_position()
            ax.set_position([box.x0 + (0.008 if start else -0.008), box.y0, box.width, box.height])
    fig.savefig(out, facecolor='white')
    plt.close(fig)


def main():
    from src.evaluate import load_pcam_test

    ASSETS_DIR.mkdir(exist_ok=True)
    leaderboard_chart(pd.read_csv(RESULTS_DIR / 'kaggle_scores.csv'), ASSETS_DIR / 'leaderboard_scores.png')
    predictions = DATA_DIR / 'pcam' / 'predictions_hybrid.npy'
    if not predictions.exists():
        raise SystemExit('Run python -m src.evaluate first: the example tiles need its predictions.')
    tiles, labels, _ = load_pcam_test()
    error_examples(tiles, labels, np.load(predictions), ASSETS_DIR / 'pcam_examples.png')


if __name__ == '__main__':
    main()
