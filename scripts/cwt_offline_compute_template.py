
from pathlib import Path
import numpy as np
import tifffile
import ptwt
import torch

CURRENT_ROOT = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_ROOT.parent.parent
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
        print()
        print(f'{path} in progress..')
        dirname = path.parts[-1] + '_' + 'cwt_offline'
        save_path = SAVE_PATH / dirname
        save_path.mkdir(parents=True, exist_ok=True)


        filename = 'template'
        temp = np.load(path / 'template.npy')
        temp = np.pad(temp, (0, 1024 - len(temp)), constant_values=np.mean(temp),  mode='constant')
        temp = torch.from_numpy(temp).float()
        img, f = ptwt.cwt(temp, scales = np.arange(1, max_amp, step), wavelet = wavelet)
        img = img.to(dtype=torch.float16)
        np.save(save_path / f'{filename}.npy', img.numpy())


if __name__ == "__main__":
    main()