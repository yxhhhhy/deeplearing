from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import torchvision
from torchvision.transforms import transforms


class MyData(Dataset):

    def __init__(self,root_dir,label_dir):
        self.root_dir=root_dir
        self.label_dir=label_dir
        self.path=os.path.join(self.root_dir,self.label_dir)
        self.img_path=os.listdir(self.path)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),  # 转为Tensor
        ])

    def __getitem__(self, idx):
        img_name=self.img_path[idx]
        img_item_path=os.path.join(self.root_dir,self.label_dir,img_name)
        img=Image.open(img_item_path)
        img=self.transform(img)
        label=self.label_dir
        return img,label

    def __len__(self):
        return len(self.path)



root_dir="hymenoptera_data/train"
label_dir1="ants"
label_dir2="bees"
ants_dataset=MyData(root_dir,label_dir1)
print(type(ants_dataset))
# bees_dataset=MyData(root_dir,label_dir2)
# train_dataset=ants_dataset+bees_dataset
# print(ants_dataset[0])
# image,label=ants_dataset[0]
# image.show()
# trans_to=transforms.ToTensor()
# ants_dataset=trans_to(ants_dataset)

if __name__=="__main__":
    ants_loader = DataLoader(ants_dataset, 4, True, num_workers=2)
    imgs,targets=next(iter(ants_loader))
    print(imgs)
    print(targets)





