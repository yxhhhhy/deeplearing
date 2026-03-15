import torch
import torch.utils.data as Data
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from model import GoodLeNet,Inception
from torchvision.datasets import ImageFolder
from PIL import  Image
def test_data_process():
    root_train = r'data\test'

    normalize = transforms.Normalize([0.162, 0.151, 0.138], [0.058, 0.052, 0.048])

    test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])

    test_data = ImageFolder(root_train, transform=test_transform)

    test_dataloader=Data.DataLoader(dataset=test_data,batch_size=1,shuffle=True,num_workers=0)

    return test_dataloader


def test_model_process(model,test_dataloader):
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=model.to(device)

    test_corrects =0.0
    test_num=0

    with torch.no_grad():
        for test_data_x,test_data_y in test_dataloader:
            test_data_x=test_data_x.to(device)
            test_data_y=test_data_y.to(device)

            model.eval()

            output=model(test_data_x)

            pre_lab=torch.argmax(output,dim=1)

            test_corrects+=torch.sum(pre_lab==test_data_y.data)

            test_num+=test_data_x.size(0)

        test_acc=test_corrects.double().item()/test_num

        print("测试的准确率为：",test_acc)

if __name__=="__main__":

    model=GoodLeNet(Inception)
    model.load_state_dict(torch.load('best_model.pth'))
    # test_datadloader=test_data_process()
    # test_model_process(model,test_datadloader)

    device="cuda" if torch.cuda.is_available() else "cpu"
    model=model.to(device)
    classes=['苹果','香蕉','葡萄','橘子','梨子']
    # with torch.no_grad():
    #     for b_x,b_y in test_datadloader:
    #         b_x=b_x.to(device)
    #         b_y=b_y.to(device)
    #
    #         model.eval()
    #
    #         output=model(b_x)
    #
    #         pre_lab=torch.argmax(output,dim=1)
    #
    #         result=pre_lab.item()
    #
    #         label=b_y.item()
    #
    #         print("预测值：",classes[result],"----------","真实值",classes[label])

    image=Image.open(r"ban.jfif")
    normalize = transforms.Normalize([0.22890568,0.19639583,0.1433638],[0.09950783,0.07997292,0.06596899])

    test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),normalize])
    image=test_transform(image)

    # print(image.shape)

    image=image.unsqueeze(0)

    with torch.no_grad():
        image=image.to(device)
        model.eval()
        output=model(image)
        pre_lab = torch.argmax(output, dim=1)
        result=pre_lab.item()
    print(classes[result])






# test_dataloader=test_data_process()