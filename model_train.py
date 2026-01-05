import copy
import time
import os

import torch
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from model import AlexNet
import torch.nn as nn
import pandas as pd
from dataset import DCIRGestureDataset

# 配置matplotlib支持中文显示
# macOS系统优先使用这些字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'STHeiti', 'Hiragino Sans GB', 'PingFang SC', 'SimHei', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def train_val_data_process(data_root):
    """
    Args:
        data_root: DCIR图像数据集的根目录路径
    """
    # 训练集数据增强
    train_transform = transforms.Compose([
        transforms.Resize(size=256),
        transforms.RandomCrop(size=227),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化到[-1, 1]
    ])
    
    # 验证集只做基本变换
    val_transform = transforms.Compose([
        transforms.Resize(size=227),
        transforms.CenterCrop(size=227),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化到[-1, 1]
    ])
    
    # 加载完整数据集
    train_dataset = DCIRGestureDataset(root_dir=data_root, transform=train_transform)
    val_dataset = DCIRGestureDataset(root_dir=data_root, transform=val_transform)
    
    # 按8:2比例划分训练集和验证集（使用固定随机种子确保一致性）
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    generator = torch.Generator().manual_seed(42)
    train_data, _ = Data.random_split(train_dataset, [train_size, val_size], generator=generator)
    _, val_data = Data.random_split(val_dataset, [train_size, val_size], generator=generator)
    
    train_dataloader = Data.DataLoader(
        dataset=train_data,
        batch_size=32,
        shuffle=True,
        num_workers=2
    )

    val_dataloader = Data.DataLoader(
        dataset=val_data,
        batch_size=32,
        shuffle=True,
        num_workers=2
    )

    return train_dataloader, val_dataloader


def init_weights(m):
    """初始化模型权重（支持BatchNorm）"""
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0, 0.01)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
        # BatchNorm层的权重和偏置初始化
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        # LayerNorm层的初始化
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


def train_model_process(model, train_dataloader, val_dataloader, num_epochs):
    # 设定训练所用到的设备，有GPU用GPU没有GPU用CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 初始化权重
    model.apply(init_weights)
    
    # 将模型放入到训练设备中
    model = model.to(device)
    
    # 使用Adam优化器，调整学习率并添加权重衰减
    # 注意：学习率太小会导致训练缓慢，建议使用0.0001-0.0002
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    # 使用学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # 计算类别权重以处理数据不平衡问题
    # Fist-Open只有402个样本，其他类别有800个样本
    class_weights = torch.tensor([
        800/402,  # Fist-Open权重（少数类别权重更高，约2.0）
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0  # 其他类别权重
    ], dtype=torch.float32).to(device)
    
    # 使用加权损失函数处理数据不平衡
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print(f"类别权重: {class_weights.cpu().numpy()}")
    # 复制当前模型的参数
    best_model_wts = copy.deepcopy(model.state_dict())

    # 初始化参数
    # 最高准确度
    best_acc = 0.0
    # 训练集损失列表
    train_loss_all = []
    # 验证集损失列表
    val_loss_all = []
    # 训练集准确度列表
    train_acc_all = []
    # 验证集准确度列表
    val_acc_all = []
    # 当前时间
    since = time.time()

    for epoch in range(num_epochs):
        print("Epoch {}/{}".format(epoch, num_epochs-1))
        print("-"*10)

        # 初始化参数
        # 训练集损失函数
        train_loss = 0.0
        # 训练集准确度
        train_corrects = 0
        # 验证集损失函数
        val_loss = 0.0
        # 验证集准确度
        val_corrects = 0
        # 训练集样本数量
        train_num = 0
        # 验证集样本数量
        val_num = 0

        # 对每一个mini-batch训练和计算
        for step, (b_x, b_y) in enumerate(train_dataloader):
            # 将特征放入到训练设备中
            b_x = b_x.to(device)
            # 将标签放入到训练设备中
            b_y = b_y.to(device)
            # 设置模型为训练模式
            model.train()

            # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测
            output = model(b_x)
            # 查找每一行中最大值对应的行标
            pre_lab = torch.argmax(output, dim=1)
            # 计算每一个batch的损失函数
            loss = criterion(output, b_y)

            # 将梯度初始化为0
            optimizer.zero_grad()
            # 反向传播计算
            loss.backward()
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # 根据网络反向传播的梯度信息来更新网络的参数，以起到降低loss函数计算值的作用
            optimizer.step()
            # 对损失函数进行累加
            train_loss += loss.item() * b_x.size(0)
            # 如果预测正确，则准确度train_corrects加1
            train_corrects += torch.sum(pre_lab == b_y.data)
            # 当前用于训练的样本数量
            train_num += b_x.size(0)
        for step, (b_x, b_y) in enumerate(val_dataloader):
            # 将特征放入到验证设备中
            b_x = b_x.to(device)
            # 将标签放入到验证设备中
            b_y = b_y.to(device)
            # 设置模型为评估模式
            model.eval()
            # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测
            output = model(b_x)
            # 查找每一行中最大值对应的行标
            pre_lab = torch.argmax(output, dim=1)
            # 计算每一个batch的损失函数
            loss = criterion(output, b_y)


            # 对损失函数进行累加
            val_loss += loss.item() * b_x.size(0)
            # 如果预测正确，则准确度train_corrects加1
            val_corrects += torch.sum(pre_lab == b_y.data)
            # 当前用于验证的样本数量
            val_num += b_x.size(0)

        # 计算并保存每一次迭代的loss值和准确率
        # 计算并保存训练集的loss值
        train_loss_all.append(train_loss / train_num)
        # 计算并保存训练集的准确率
        train_acc_all.append(train_corrects.double().item() / train_num)

        # 计算并保存验证集的loss值
        val_loss_all.append(val_loss / val_num)
        # 计算并保存验证集的准确率
        val_acc_all.append(val_corrects.double().item() / val_num)

        # 更新学习率
        scheduler.step()

        print("{} train loss:{:.4f} train acc: {:.4f}".format(epoch, train_loss_all[-1], train_acc_all[-1]))
        print("{} val loss:{:.4f} val acc: {:.4f}".format(epoch, val_loss_all[-1], val_acc_all[-1]))
        print(f"当前学习率: {optimizer.param_groups[0]['lr']:.6f}")

        if val_acc_all[-1] > best_acc:
            # 保存当前最高准确度
            best_acc = val_acc_all[-1]
            # 保存当前最高准确度的模型参数
            best_model_wts = copy.deepcopy(model.state_dict())

        # 计算训练和验证的耗时
        time_use = time.time() - since
        print("训练和验证耗费的时间{:.0f}m{:.0f}s".format(time_use//60, time_use%60))

    # 选择最优参数，保存最优参数的模型
    model.load_state_dict(best_model_wts)
    # 保存模型到当前目录
    torch.save(best_model_wts, "./best_model.pth")
    print(f"模型已保存到 ./best_model.pth，最佳验证准确率: {best_acc:.4f}")


    train_process = pd.DataFrame(data={"epoch":range(num_epochs),
                                       "train_loss_all":train_loss_all,
                                       "val_loss_all":val_loss_all,
                                       "train_acc_all":train_acc_all,
                                       "val_acc_all":val_acc_all,})

    return train_process


def matplot_acc_loss(train_process):
    # 显示每一次迭代后的训练集和验证集的损失函数和准确率
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_process['epoch'], train_process.train_loss_all, "ro-", label="Train loss")
    plt.plot(train_process['epoch'], train_process.val_loss_all, "bs-", label="Val loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("Loss")
    plt.title("Loss曲线")
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_process['epoch'], train_process.train_acc_all, "ro-", label="Train acc")
    plt.plot(train_process['epoch'], train_process.val_acc_all, "bs-", label="Val acc")
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.title("准确率曲线")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    # 保存图片
    plt.savefig("training_curves.png", dpi=150, bbox_inches='tight')
    print("训练曲线已保存到 training_curves.png")
    
    # 尝试显示图片，如果失败则跳过（适用于无GUI环境）
    try:
        plt.show(block=False)  # 非阻塞显示
        plt.pause(0.1)  # 短暂暂停以确保图形渲染
    except Exception as e:
        print(f"无法显示图形窗口（这在无GUI环境中是正常的）: {e}")
    
    plt.close()  # 关闭图形以释放内存


if __name__ == '__main__':
    # DCIR图像数据集路径（桌面上的DividedData文件夹）
    data_root = os.path.expanduser("~/Desktop/DividedData")
    
    # 检查路径是否存在
    if not os.path.exists(data_root):
        print(f"错误: 找不到数据集路径 {data_root}")
        print("请确保DCIR图像文件夹在桌面上")
        exit(1)
    
    # 加载需要的模型
    model = AlexNet()
    # 加载数据集
    train_data, val_data = train_val_data_process(data_root)
    # 利用现有的模型进行模型的训练
    train_process = train_model_process(model, train_data, val_data, num_epochs=40)
    matplot_acc_loss(train_process)
