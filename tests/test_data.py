import subprocess
import zipfile
from pathlib import Path

import pytest

from src import data


@pytest.fixture
def kaggle(monkeypatch):
    """Stand-in for the kaggle tool that records its calls and writes the archive the real one would"""
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        folder = Path(cmd[cmd.index('-p') + 1])
        if 'competitions' in cmd:
            names = ['train/a.tif', 'test/b.tif', 'train_labels.csv', 'sample_submission.csv']
            archive = data.COMPETITION
        else:
            names, archive = [data.SLIDE_FILE], data.SLIDE_DATASET.split('/')[1]
        with zipfile.ZipFile(folder / f'{archive}.zip', 'w') as z:
            for name in names:
                z.writestr(name, 'x')
        return subprocess.CompletedProcess(cmd, 0, stdout='')

    monkeypatch.setattr(data.shutil, 'which', lambda _: 'kaggle')
    monkeypatch.setattr(data.subprocess, 'run', run)
    return calls


def test_downloads_once_and_cleans_up(kaggle, tmp_path):
    data.ensure_data(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*data.COMPETITION_FILES, data.SLIDE_FILE])
    data.ensure_data(tmp_path)
    assert len(kaggle) == 2


def test_refused_download_points_to_the_rules(kaggle, tmp_path, monkeypatch):
    refused = subprocess.CompletedProcess([], 1, stdout='403 Client Error: Forbidden')
    monkeypatch.setattr(data.subprocess, 'run', lambda *a, **k: refused)
    with pytest.raises(RuntimeError, match=r'403(.|\n)*competition rules at https://\S+/rules'):
        data.ensure_data(tmp_path)


def test_missing_kaggle_tool_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(data.shutil, 'which', lambda _: None)
    with pytest.raises(RuntimeError, match='pip install kaggle'):
        data.ensure_data(tmp_path)
