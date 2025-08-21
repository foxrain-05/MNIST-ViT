import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import MNIST
from torchvision import transforms


class DataSet(Dataset):
    def __init__(self):
        mnist_data = MNIST(root="data", train=True, download=True)
        self.data = torch.Tensor(mnist_data.data)
        self.data = self.data / 255.0
        self.data = self.data.unsqueeze(1)
        self.labels = torch.LongTensor(mnist_data.targets)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item], self.labels[item]
