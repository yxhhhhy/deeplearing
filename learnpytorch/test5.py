import torchvision
from torchvision import transforms

datasets_tran=transforms.Compose([transforms.ToTensor()])
train_set=torchvision.datasets.CIFAR10(root="./dataset",train=True,transform=datasets_tran,download=True)
test_set=torchvision.datasets.CIFAR10(root="./dataset",train=False,transform=datasets_tran,download=True)
