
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

DATASET_CWT_PATHS= [
    Path('E:\\data') / 'clean_water_10m_cwt_offline',
    Path('E:\\data') / 'clean_water_13m_cwt_offline',
    Path('E:\\data') / 'clean_water_15m_cwt_offline',
    Path('E:\\data') / 'clean_water_20m_cwt_offline',
]
CONFIG_DATA_PATH = PROJECT_ROOT / 'data'
SAVE_PATH = Path('E:\\data')


def main():

    for path in DATASET_CWT_PATHS:
        path = path
        print()
        print(f'{path} in progress..')
        dirname = path.parts[-2] + '_' + 'rows'


        for file in path.glob("*.pt"):
            filename = file.stem.zfill(3)
            tensor = torch.load(file)
            for i in range(tensor.shape[1]):
                row = tensor[:,i,:].contiguous()
                # row = row.unsqueeze(1)
                print(row)
                torch.save(row,path / f'{filename}_{str(i).zfill(4)}.pt')
if __name__ == "__main__":
    main()