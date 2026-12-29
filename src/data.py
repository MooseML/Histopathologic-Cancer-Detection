"""
Fetch the competition data into data/. It is not committed: the competition rules prohibit redistributing it.

    python -m src.data
"""
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from src.config import DATA_DIR

COMPETITION = 'histopathologic-cancer-detection'
URL = f'https://www.kaggle.com/competitions/{COMPETITION}'
SLIDE_DATASET = 'tywangty/histopathologiccancerwsi'   # which slide each training tile was cut from
SLIDE_FILE = 'patch_id_wsi.csv'
COMPETITION_FILES = ('train', 'test', 'train_labels.csv', 'sample_submission.csv')


def _kaggle(args, help_text):
    if shutil.which('kaggle') is None:
        raise RuntimeError(f'The kaggle command line tool is not installed (pip install kaggle). {help_text}')
    # only stdout is captured, so the progress bar still shows
    return subprocess.run(['kaggle', *args], stdout=subprocess.PIPE, text=True).stdout.strip()


def _download(args, archive_name, data_dir, help_text):
    """Download one archive next to its destination, unpack it, then remove it"""
    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        output = _kaggle([*args, '-p', tmp], help_text)
        archive = Path(tmp) / archive_name
        if not archive.exists():
            raise RuntimeError(f'Kaggle download failed. {output}\n{help_text}')
        with zipfile.ZipFile(archive) as z:
            z.extractall(data_dir)


def ensure_data(data_dir=DATA_DIR):
    """Download whatever is missing: the competition files (about 6 GB zipped) and the slide list"""
    data_dir = Path(data_dir)
    if not all((data_dir / name).exists() for name in COMPETITION_FILES):
        print(f'Downloading the competition data to {data_dir}. This is about 6 GB.', flush=True)
        _download(['competitions', 'download', '-c', COMPETITION], f'{COMPETITION}.zip', data_dir,
                  f'Accept the competition rules at {URL}/rules and set up a Kaggle API token, then try again. '
                  f'Or download the files from {URL}/data and unzip them into {data_dir}')
    if not (data_dir / SLIDE_FILE).exists():
        page = f'https://www.kaggle.com/datasets/{SLIDE_DATASET}'
        _download(['datasets', 'download', '-d', SLIDE_DATASET], f"{SLIDE_DATASET.split('/')[1]}.zip", data_dir,
                  f'Or download {SLIDE_FILE} from {page} and put it in {data_dir}')
    print(f'Data is ready in {data_dir}')


if __name__ == '__main__':
    try:
        ensure_data()
    except RuntimeError as error:
        raise SystemExit(str(error))
