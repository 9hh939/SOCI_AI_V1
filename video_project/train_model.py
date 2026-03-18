from ultralytics import YOLO
import os

if __name__ == '__main__':
    # Initialize the YOLOv8 classification model (nano version is fast and lightweight)
    # 初始化 YOLOv8 分类模型（nano 版本速度快，适合实时检测）
    model = YOLO('yolov8n-cls.pt')

    # ⚠️ IMPORTANT: Change this to your actual dataset path!
    # ⚠️ 极其重要：将这里改成你电脑里 dataset 文件夹的实际绝对路径
    # Make sure this folder contains 'train' and 'val' subfolders.
    # 确保这个 dataset 目录下有 'train' 和 'val' 两个子文件夹。
    dataset_path = r'D:\desktop_3\SRTP\dataset'

    print("🚀 Starting training process...")
    
    # Start training
    # 开始训练（核心修改：添加device='cpu'）
results = model.train(
    data=dataset_path,  # 数据集路径
    epochs=50,          # 训练轮数（CPU训练建议减小，比如10-30）
    batch=8,            # 批次大小（CPU训练建议减小，避免内存不足）
    imgsz=224,          # 输入图片尺寸
    device='cpu',       # 强制使用CPU（关键！解决报错的核心）
    patience=5,         # 早停耐心值
    save=True,          # 保存最佳模型
    project='runs/cls', # 训练结果保存路径
    name='yolov8n_cls_train'  # 训练任务名称
)

# 验证模型
metrics = model.val()
print(f"验证集准确率：{metrics.top1:.2f}")