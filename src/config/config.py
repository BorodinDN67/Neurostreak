import pathlib
import yaml
import mlflow

from neurostreak.model import NeurostreakArch, NeuroStreakBackboneGH
from neurostreak.model import NeuroStreakHead, NeuroStreakBackbone, NeuroStreakEmbedding, NeuroStreakEmbeddingGPU, NeuroStreakEmbeddingGH
from torch.utils.data import DataLoader


class Config:
    def __init__(self):
        self.config = None
        self.train_config = None


    def load_model_config(self, path: str | pathlib.Path):
        with open(path, 'r') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        self.config = config
        for key, value in config.items():
            print(key, value)
            setattr(self, key, value)
        print('//////////////////////////////////////////////////////////////////////')
        print()
        print('Конфиг модели успешно загружен')


    def load_train_config(self, path: str | pathlib.Path):
        with open(path, 'r') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        self.train_config = config
        for key_, value_ in config.items():
            for key, value in value_.items():
                print(key, value)
                setattr(self, key, value)
        print('//////////////////////////////////////////////////////////////////////')
        print()
        print('Конфиг обучения успешно загружен')

    def get_model_from_config(self):
        if self.config is None:
            print('Пожалуйста, загрузите модель с помощью метода load данного объекта')
            return None

        if self.config['name']  == 'NeuroStreak_0.0.1':
            head = NeuroStreakHead(
                spectral_dim = self.head['spectral_dim'],
                wavelet_dim  = self.head['wavelet_dim'],
                embedding_dim = self.head['embedding_dim'],
            )

            backbone = NeuroStreakBackbone(
                hidden_dim = self.backbone['hidden_dim'],
                num_heads=self.backbone['num_heads'],
                depth=self.backbone['depth'],
            )

            embedding = NeuroStreakEmbeddingGPU(
                max_amp= self.embedding['max_amp'],
                step = self.embedding['step'],
                wavelet = self.embedding['wavelet'],
                offline = self.embedding['offline']
            )
        if self.config['name'] == 'NeuroStreak_0.0.2':
            head = NeuroStreakHead(
                spectral_dim=self.head['spectral_dim'],
                wavelet_dim=self.head['wavelet_dim'],
                embedding_dim=self.head['embedding_dim'],
            )

            backbone = NeuroStreakBackboneGH(
                hidden_dim=self.backbone['hidden_dim'],
                num_heads=self.backbone['num_heads'],
                depth=self.backbone['depth'],
            )

            embedding = NeuroStreakEmbeddingGH(
                window_size=self.embedding['window_size'],
                step=self.embedding['step'],
                n_mode=self.embedding['n_mode'],
                sigma_scale=self.embedding['sigma_scale']
            )

        model = NeurostreakArch(head = head,backbone =  backbone,embedding =  embedding,config =  self.config)
        return model
    def get_chechpoint(
        self,
        path: str | pathlib.Path,
        model,
        optimizer,
        scheduler = None,
    ):
        epoch = self.epoch
        run_id = self.run_id

        mlflow_path = path / run_id / 'artifacts' / 'checkpoints' / f'epoch_{str(epoch).zfill(3)}'
        checkpoint = mlflow.pytorch.load_state_dict(str(mlflow_path), weights_only = False )
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])

        start_epoch = checkpoint['epoch'] + 1
        global_step = checkpoint['global_step'] + 1
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint['scheduler'])
        return start_epoch, global_step

    def get_optimizer_from_config(self, optimizer, model):
        return optimizer(model.parameters(), lr = float(self.lr))

    def get_scheduler_from_config(self, scheduler, optimizer):
        return scheduler(optimizer, T_max = float(self.T_max), eta_min = float(self.eta_min))

    def get_trainer_from_config(self, trainer, start_epoch = 0, global_step = 0):
        return trainer(self.epochs, start_epoch = start_epoch, global_step = global_step)

    def get_dataloaders_from_config(self, dataset):
        return DataLoader(
            dataset = dataset,
            batch_size = self.batch_size,
            shuffle = self.shuffle,
        )

def flatten_dict(d, parent_key="", sep="."):
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items

