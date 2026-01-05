import torch
import torch.utils.data as Data
from torchvision import transforms
import os
from model import AlexNet
from dataset import DCIRGestureDataset


def test_data_process(data_root):
    """
    处理测试数据
    Args:
        data_root: DCIR图像数据集的根目录路径
    """
    # 数据变换：调整大小并转换为张量
    # 使用Resize(227)然后CenterCrop(227)确保输出是227x227的正方形
    # 注意：必须与训练时的归一化保持一致
    transform = transforms.Compose([
        transforms.Resize(size=227),
        transforms.CenterCrop(size=227),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])  # 与训练时保持一致，归一化到[-1, 1]
    ])
    
    # 加载测试数据集
    test_data = DCIRGestureDataset(root_dir=data_root, transform=transform)
    
    test_dataloader = Data.DataLoader(
        dataset=test_data,
        batch_size=1,
        shuffle=True,
        num_workers=0
    )
    return test_dataloader, test_data


def test_model_process(model, test_dataloader):
    # 设定测试所用到的设备，有GPU用GPU没有GPU用CPU
    device = "cuda" if torch.cuda.is_available() else 'cpu'

    # 讲模型放入到训练设备中
    model = model.to(device)

    # 初始化参数
    test_corrects = 0.0
    test_num = 0

    # 只进行前向传播计算，不计算梯度，从而节省内存，加快运行速度
    with torch.no_grad():
        for test_data_x, test_data_y in test_dataloader:
            # 将特征放入到测试设备中
            test_data_x = test_data_x.to(device)
            # 将标签放入到测试设备中
            test_data_y = test_data_y.to(device)
            # 设置模型为评估模式
            model.eval()
            # 前向传播过程，输入为测试数据集，输出为对每个样本的预测值
            output= model(test_data_x)
            # 查找每一行中最大值对应的行标
            pre_lab = torch.argmax(output, dim=1)
            # 如果预测正确，则准确度test_corrects加1
            test_corrects += torch.sum(pre_lab == test_data_y.data)
            # 将所有的测试样本进行累加
            test_num += test_data_x.size(0)

    # 计算测试准确率
    test_acc = test_corrects.double().item() / test_num
    print("测试的准确率为：", test_acc)


if __name__ == "__main__":
    # DCIR图像数据集路径（桌面上的DividedData文件夹）
    data_root = os.path.expanduser("~/Desktop/DividedData")
    
    # 检查路径是否存在
    if not os.path.exists(data_root):
        print(f"错误: 找不到数据集路径 {data_root}")
        print("请确保DCIR图像文件夹在桌面上")
        exit(1)
    
    # 加载模型
    model = AlexNet()
    model_path = './best_model.pth'
    
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件 {model_path}")
        print("请先运行 model_train.py 训练模型")
        exit(1)
    
    model.load_state_dict(torch.load(model_path))
    print("模型加载成功！")
    
    # 利用现有的模型进行模型的测试
    test_dataloader, test_dataset = test_data_process(data_root)
    test_model_process(model, test_dataloader)

    # 设定测试所用到的设备，有GPU用GPU没有GPU用CPU
    device = "cuda" if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    # 获取手势类别名称
    classes = test_dataset.classes
    print(f"\n手势类别: {classes}")
    print("\n开始预测示例...")
    
    with torch.no_grad():
        for i, (b_x, b_y) in enumerate(test_dataloader):
            if i >= 10:  # 只显示前10个预测结果
                break
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            # 设置模型为验证模型
            model.eval()
            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            result = pre_lab.item()
            label = b_y.item()
            print(f"样本 {i+1}: 预测值: {classes[result]} ------ 真实值: {classes[label]}")








