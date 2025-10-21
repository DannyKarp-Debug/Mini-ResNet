import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt


from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent
print(PROJECT_DIR) # = C:\Users\riko6\Desktop\NN course\Residual Network\Mini ResNet

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Hyper parameters
num_epochs = 30
batch_size = 100
learning_rate = 0.001

# Image preprocessing modules
transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Pad(4),
                                transforms.RandomHorizontalFlip(),
                                transforms.RandomCrop(32),
                                transforms.ToTensor()])

# CIFAR-10 dataset
train_dataset = datasets.CIFAR10(root=PROJECT_DIR / 'data',
                                   train=True,
                                   download=True,
                                   transform=transform)

test_dataset = datasets.CIFAR10(root=PROJECT_DIR / 'data',
                                  train=False,
                                  transform=transform)

# Data loaders
train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                           batch_size=batch_size,
                                           shuffle=True)

test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                          batch_size=batch_size,    
                                          shuffle=False)
                                          
