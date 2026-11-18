import pathlib
import matplotlib.pyplot as plt
import torch


path = pathlib.Path('C:\\Users\\supervisor.LTCPC-280426-01\\PycharmProjects\\NeuroStreak\\data\\clean_water_10m_cwt_offline')

for file in path.glob("*.pt"):
    tens = torch.load(file)
    print(tens.shape)
    break