import torch
import torch.multiprocessing as mp

from config import Config
from dataset import build
from training import Trainer


def run(rank, world, config):
    Trainer(config, rank, world).train()


if __name__ == "__main__":
    config = Config()
    build(config)
    world = max(1, torch.cuda.device_count())
    mp.spawn(run, args=(world, config), nprocs=world)
