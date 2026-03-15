import copy
import time
import torchvision
import pandas as pd
from torchvision.datasets import FashionMNIST
import numpy as np
from torchvision import  transforms
import torch.utils.data as Date
import matplotlib.pyplot as plt
from model import ResNet18,Residual
import torch
import torch.nn as nn
from torchvision.datasets import ImageFolder


def train_val_data_process():
    root_train='data/train'
    normalize = transforms.Normalize([0.17263485,0.15147247,0.14267451], [0.0736155,0.06216329,0.05930814])

    train_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),normalize])

    train_data = ImageFolder(root_train, transform=train_transform)
    train_data,val_data=Date.random_split(train_data,[round(0.8*len(train_data)),round((0.2*len(train_data)))])
    train_dataloader=Date.DataLoader(dataset=train_data,batch_size=32,shuffle=True,num_workers=2)
    val_dataloader=Date.DataLoader(dataset=val_data,batch_size=32,shuffle=False,num_workers=2)
    return train_dataloader,val_dataloader


def tarin_model_process(model,train_dataloader,val_dataloader,num_epochs):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    optimizer=torch.optim.Adam(model.parameters(),lr=0.001)

    # params_1x=[param for name,param in model.named_parameters() if name not in ['fc.weight','fc.bias']]

    # optimizer=torch.optim.Adam([{'params':params_1x,'lr':1e-5},{'params':model.fc.parameters(),'lr':1e-5}])
    criterion=nn.CrossEntropyLoss()

    model =model.to(device)

    best_model_wts =copy.deepcopy(model.state_dict())

    best_acc=0.0
    train_loss_all=[]
    val_loss_all=[]
    train_acc_all=[]
    val_acc_all=[]
    since=time.time()

    for epoch in range(num_epochs):
        print("Epoch {}/{}".format(epoch,num_epochs-1))
        print("-"*10)

        train_loss=0.0
        train_corrects=0

        val_loss = 0.0
        val_corrects = 0

        train_num=0
        val_num=0

        for step,(b_x,b_y) in enumerate(train_dataloader):
            b_x=b_x.to(device)
            b_y=b_y.to(device)

            model.train()

            output=model(b_x)

            pre_lab=torch.argmax(output,dim=1)

            loss=criterion(output,b_y)

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            train_loss+=loss.item()*b_x.size(0)

            train_corrects+=torch.sum(pre_lab==b_y.data)

            train_num+=b_x.size(0)

        for step,(b_x,b_y) in enumerate(val_dataloader):
            b_x=b_x.to(device)
            b_y=b_y.to(device)

            model.eval()
            output=model(b_x)

            pre_lab=torch.argmax(output,dim=1)

            loss=criterion(output,b_y)

            val_loss+=loss.item()*b_x.size(0)
            val_corrects+=torch.sum(pre_lab==b_y.data)

            val_num+=b_x.size(0)


        train_loss_all.append(train_loss/train_num)

        val_loss_all.append(val_loss/val_num)

        train_acc_all.append(train_corrects.double().item()/train_num)

        val_acc_all.append(val_corrects.double().item()/val_num)

        print(("{} train loss:{:.4f} train acc:{:.4f}".format(epoch,train_loss_all[-1],train_acc_all[-1])))
        print(("{} val loss:{:.4f} val acc:{:.4f}".format(epoch,val_loss_all[-1],val_acc_all[-1])))

        if(val_acc_all[-1]>best_acc):
            best_acc=val_acc_all[-1]
            best_model_wts=copy.deepcopy(model.state_dict())


        time_use=time.time()-since
        print("训练耗费的时间{:.0f}m{:.0f}s".format(time_use//60,time_use%60))


    torch.save(best_model_wts, 'C:/Users/86175/Desktop/deep learning/ResNet-1/best_model.pth')

    train_process = pd.DataFrame(data={"epoch": range(num_epochs),
                                       "train_loss_all": train_loss_all,
                                       "val_loss_all": val_loss_all,
                                       "train_acc_all": train_acc_all,
                                       "val_acc_all": val_acc_all, })


    return train_process



def matplot_acc_loss(train_process):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(train_process["epoch"],train_process.train_loss_all,'ro-',label="train loss")
    plt.plot(train_process["epoch"],train_process.val_loss_all,'bs-',label="val loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")

    plt.subplot(1,2,2)
    plt.plot(train_process["epoch"],train_process.train_acc_all,'ro-',label="train acc")
    plt.plot(train_process["epoch"],train_process.val_acc_all,'bs-',label="val acc")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.show()

if __name__=="__main__":
    # ResNet18=torchvision.models.resnet18(pretrained=True)
    # ResNet18.fc=nn.Linear(ResNet18.fc.in_features,2)
    # nn.init.xavier_normal_(ResNet18.fc.weight)
    ResNet18=ResNet18(Residual)
    train_dataloader,val_dataloader=train_val_data_process()
    train_process=tarin_model_process(ResNet18, train_dataloader, val_dataloader, 20)
    matplot_acc_loss(train_process)