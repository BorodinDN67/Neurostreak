from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
from PIL import Image
import torch

class NeuroStreakDataset(Dataset):
    def __init__(self, root_dir, groundtruth = True   ):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.image_path = self.root_dir  / 'data'
        self.labels_path = self.root_dir / 'groundtruth.npy'
        self.template_path = self.root_dir / 'template.npy'
        self.groundtruth = groundtruth

        self.len = len(list(Path(self.image_path).glob('*.tif')) )
        self.dim = 2048
        self.cashe = dict()
        self.template_len = 1024

    def __len__(self):
        return self.len * self.dim

    def image(self, idx):
        if idx in self.cashe:
            return self.cashe[idx]
        else:
            filename = idx + '.tif'
            img = np.array(Image.open(self.image_path /filename))
            self.cashe[idx] = img
            return self.cashe[idx]


    def __getitem__(self, idx):
        img_n, row = idx // self.dim + 1, idx % self.dim

        template = np.load(self.template_path)
        template = np.pad(template,(0, self.template_len - len(template)), constant_values = np.mean(template), mode='constant')

        labels = None

        if self.groundtruth:
            labels = np.load(self.labels_path)[row, img_n-1]

        img = self.image(str(img_n).zfill(3))

        signal = img[row]

        if self.groundtruth:
            return (torch.tensor(signal).to(dtype=torch.float32),
                    torch.tensor(template).to(dtype=torch.float32),
                    torch.tensor(labels).to(dtype=torch.float32)
                )
        else:
            return (
                torch.tensor(signal).to(dtype=torch.float32),
                torch.tensor(template).to(dtype=torch.float32)
            )

class NeuroStreakConcatDataset(Dataset):
    def __init__(self, root_dirs: str | list | Path, groundtruth = True   ):
        super().__init__()


        if not isinstance(root_dirs, list):
            self.root_dir = [Path(root_dirs)]
        else:
            self.root_dir = [Path(root_dir) for root_dir in root_dirs]

        self.datasets = []
        for root_dir in self.root_dir:
            self.datasets.append(NeuroStreakDataset(root_dir = root_dir,groundtruth = groundtruth))

        self.lens = [len(dataset) for dataset in self.datasets]
        self.len = sum(self.lens)
        self.dim = self.datasets[0].dim

    def __len__(self):
        return self.len


    def lens(self):
        return self.lens

    def __getitem__(self, idx):

        number_dataset = 0
        for i, l in enumerate(self.lens):
            if idx >= l:
                idx -= l
            else:
                number_dataset = i
                break

        dataset = self.datasets[number_dataset]

        return dataset.__getitem__(idx)

class NeuroStreakDatasetOffline(Dataset):
    def __init__(self, root_dir, root_cwt_dir, groundtruth = True, cash = False   ):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.image_path = Path(root_cwt_dir)
        self.labels_path = self.root_dir / 'groundtruth.npy'
        self.template_path = self.root_dir / 'template.npy'

        self.groundtruth = groundtruth

        self.len = len(list(Path(self.image_path).glob('*.tif')) )
        self.dim = 2048
        self.cashe = dict()
        self.template_len = 1024
        self.cash = cash

    def __len__(self):
        return self.len * self.dim

    def image(self, idx):
        if self.cash:
            if idx in self.cashe:
                return self.cashe[idx]
            else:
                filename = idx + '.pt'
                img = torch.load(self.image_path /filename)
                self.cashe[idx] = img
                return self.cashe[idx]
        else:
            filename = idx + '.pt'
            return torch.load(self.image_path / filename)


    def __getitem__(self, idx):
        img_n, row = idx // self.dim + 1, idx % self.dim

        template = np.load(self.template_path)
        template = np.pad(template,(0, self.template_len - len(template)), constant_values = np.mean(template), mode='constant')

        labels = None

        if self.groundtruth:
            labels = np.load(self.labels_path)[row, img_n-1]

        img = self.image(str(img_n).zfill(3))

        signal = img[:,row,:]

        if self.groundtruth:
            return (torch.tensor(signal).to(dtype=torch.float32),
                    torch.tensor(template).to(dtype=torch.float32),
                    torch.tensor(labels).to(dtype=torch.float32)
                )
        else:
            return (
                torch.tensor(signal).to(dtype=torch.float32),
                torch.tensor(template).to(dtype=torch.float32)
            )

class NeuroStreakConcatDatasetOffline(Dataset):
    def __init__(self, root_dirs: str | list | Path, root_cwt_dir:str | list | Path, groundtruth = True   ):
        super().__init__()


        if not isinstance(root_dirs, list):
            self.root_dir = [Path(root_dirs)]
        else:
            self.root_dir = [Path(root_dir) for root_dir in root_dirs]

        if not isinstance(root_cwt_dir, list):
            self.root_cwt_dir = [Path(root_cwt_dir)]
        else:
            self.root_cwt_dir = [Path(root_cwt_dir) for root_cwt_dir in root_cwt_dir]

        self.datasets = []

        for root_dir,root_cwt_dir  in zip(self.root_dir, self.root_cwt_dir):
            self.datasets.append(NeuroStreakDatasetOffline(root_dir = root_dir,root_cwt_dir=root_cwt_dir, groundtruth = groundtruth,))

        self.lens = [len(dataset) for dataset in self.datasets]
        self.len = sum(self.lens)
        self.dim = self.datasets[0].dim

    def __len__(self):
        return self.len


    def lens(self):
        return self.lens

    def __getitem__(self, idx):

        number_dataset = 0
        for i, l in enumerate(self.lens):
            if idx >= l:
                idx -= l
            else:
                number_dataset = i
                break

        dataset = self.datasets[number_dataset]

        return dataset.__getitem__(idx)
