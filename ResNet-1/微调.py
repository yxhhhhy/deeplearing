import torch
import torchvision

pretrain_net=torchvision.models.resnet18(pretrained=True)
print(pretrain_net.fc)