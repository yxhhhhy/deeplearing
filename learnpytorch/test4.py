from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from PIL import Image

writer=SummaryWriter("logs")
img=Image.open("hymenoptera_data/train/ants/0013035.jpg")
trans_totensor=transforms.ToTensor()
img_to=trans_totensor(img)
writer.add_image("Totensor",img_to,1)

trans_norm=transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
img_no=trans_norm(img_to)
writer.add_image("Totensor",img_no,2)

# print(img.size)
trans_resize=transforms.Resize((512,512))
img_re=trans_resize(img_to)
writer.add_image("Totensor",img_re,3)


trans_resize_2=transforms.Resize(512)
trans_compose=transforms.Compose([trans_totensor,trans_resize_2])
img_re2=trans_compose(img)
writer.add_image("Tosensor",img_re2,4)


writer.close()