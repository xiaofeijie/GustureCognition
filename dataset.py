import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
from PIL import Image


class DCIRGestureDataset(Dataset):
    """DCIR手势图像数据集（PNG格式）"""
    
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir: 数据集根目录，包含各个手势类别的文件夹
            transform: 图像变换
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.classes = []
        
        # 获取所有类别文件夹（排除系统文件夹）
        gesture_folders = sorted([d for d in os.listdir(root_dir) 
                                 if os.path.isdir(os.path.join(root_dir, d)) 
                                 and not d.startswith('__') 
                                 and not d.startswith('.')])
        
        # 为每个类别分配标签
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(gesture_folders)}
        self.idx_to_class = {idx: cls_name for cls_name, idx in self.class_to_idx.items()}
        self.classes = gesture_folders
        
        # 遍历每个类别文件夹，查找DCIR_images子文件夹中的DCIR.png文件
        # 注意：只加载以_DCIR.png结尾的文件，不加载_CIR.png和_DCIR_Full.png
        for class_name in gesture_folders:
            class_dir = os.path.join(root_dir, class_name)
            dcir_images_dir = os.path.join(class_dir, 'DCIR_images')
            
            if os.path.exists(dcir_images_dir):
                # 只获取以_DCIR.png结尾的文件（排除_CIR.png和_DCIR_Full.png）
                # 使用精确匹配确保只加载_DCIR.png，不匹配_DCIR_Full.png
                png_files = [f for f in os.listdir(dcir_images_dir) 
                            if f.endswith('_DCIR.png') and not f.endswith('_DCIR_Full.png')]
                for png_file in png_files:
                    png_path = os.path.join(dcir_images_dir, png_file)
                    self.samples.append((png_path, self.class_to_idx[class_name]))
        
        print(f"找到 {len(self.samples)} 个样本，共 {len(self.classes)} 个类别")
        print(f"类别: {self.classes}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        png_path, label = self.samples[idx]
        
        # 加载PNG图像文件
        try:
            # 使用PIL直接加载PNG图像
            image = Image.open(png_path)
            
            # 如果是RGBA或RGB，转换为灰度图
            if image.mode != 'L':
                image = image.convert('L')
            
            # 应用变换
            if self.transform:
                image = self.transform(image)
            
            return image, label
            
        except Exception as e:
            print(f"加载 {png_path} 时出错: {e}")
            # 返回一个黑色图像作为占位符
            image = Image.new('L', (227, 227), 0)
            if self.transform:
                image = self.transform(image)
            return image, label

