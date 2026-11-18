
from pathlib import Path
import numpy as np
import tifffile
import ptwt
import matplotlib.pyplot as plt
import torch
import time

CURRENT_ROOT = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_ROOT.parent.parent.parent
CONFIG_PATH = PROJECT_ROOT /  Path('src/config/config.yaml')
CONFIG_TRAIN = PROJECT_ROOT /  Path('src/config/config_train.yaml')
#Пожалуйста, пока что важно в порядке возрастания их заполнять ((
DATASET_PATHS =[
    PROJECT_ROOT / 'data'/'clean_water_10m',
    PROJECT_ROOT /'data'/'clean_water_13m',
    PROJECT_ROOT / 'data'/'clean_water_15m',
    PROJECT_ROOT / 'data'/'clean_water_20m',
]
CONFIG_DATA_PATH = PROJECT_ROOT / 'data'
SAVE_PATH = Path('E:\\data')
wavelet = 'gaus1'
max_amp = 101
step = 1


def main():

    for path in DATASET_PATHS:
        path = path / 'data'
        print()
        print(f'{path} in progress..')
        dirname = path.parts[-2] + '_' + 'cwt_offline'
        save_path = SAVE_PATH / dirname
        save_path.mkdir(parents=True, exist_ok=True)

        for file in path.glob("*.tif"):
            filename = file.stem.zfill(3)

            tif = tifffile.imread(file)
            tif = torch.from_numpy(tif).float()
            img, f = ptwt.cwt(tif, scales = np.arange(1, max_amp, step), wavelet = wavelet)
            img = img.to(dtype=torch.float16)
            torch.save(img, save_path / f'{filename}.pt')


if __name__ == "__main__":
    main()