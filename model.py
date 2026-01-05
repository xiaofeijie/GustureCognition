import torch
from torch import nn
from torchsummary import summary
import torch.nn.functional as F


class AlexNet(nn.Module):
    def __init__(self):
        super(AlexNet, self).__init__()
        # 第一个卷积块：Conv -> BN -> ReLU -> MaxPool
        self.c1 = nn.Conv2d(in_channels=1, out_channels=96, kernel_size=11, stride=4)
        self.bn1 = nn.BatchNorm2d(96)
        self.relu1 = nn.ReLU(inplace=True)
        self.s2 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # 第二个卷积块：Conv -> BN -> ReLU -> MaxPool
        self.c3 = nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, padding=2)
        self.bn3 = nn.BatchNorm2d(256)
        self.relu3 = nn.ReLU(inplace=True)
        self.s4 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # 第三个卷积块：Conv -> BN -> ReLU
        self.c5 = nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(384)
        self.relu5 = nn.ReLU(inplace=True)
        
        # 第四个卷积块：Conv -> BN -> ReLU
        self.c6 = nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(384)
        self.relu6 = nn.ReLU(inplace=True)
        
        # 第五个卷积块：Conv -> BN -> ReLU -> MaxPool
        self.c7 = nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(256)
        self.relu7 = nn.ReLU(inplace=True)
        self.s8 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # 全连接层
        self.flatten = nn.Flatten()
        self.f1 = nn.Linear(6*6*256, 4096)
        self.ln_f1 = nn.LayerNorm(4096)  # 使用LayerNorm替代BatchNorm1d
        self.relu_f1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(0.5)
        
        self.f2 = nn.Linear(4096, 4096)
        self.ln_f2 = nn.LayerNorm(4096)  # 使用LayerNorm替代BatchNorm1d
        self.relu_f2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(0.5)
        
        self.f3 = nn.Linear(4096, 8)  # 8个手势类别


    def forward(self, x):
        # 第一个卷积块
        x = self.c1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.s2(x)
        
        # 第二个卷积块
        x = self.c3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.s4(x)
        
        # 第三个卷积块
        x = self.c5(x)
        x = self.bn5(x)
        x = self.relu5(x)
        
        # 第四个卷积块
        x = self.c6(x)
        x = self.bn6(x)
        x = self.relu6(x)
        
        # 第五个卷积块
        x = self.c7(x)
        x = self.bn7(x)
        x = self.relu7(x)
        x = self.s8(x)

        # 全连接层
        x = self.flatten(x)
        x = self.f1(x)
        x = self.ln_f1(x)  
        x = self.relu_f1(x)
        x = self.dropout1(x)
        
        x = self.f2(x)
        x = self.ln_f2(x)  
        x = self.relu_f2(x)
        x = self.dropout2(x)
        
        x = self.f3(x)
        return x


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AlexNet().to(device)
    print(summary(model, (1, 227, 227)))




