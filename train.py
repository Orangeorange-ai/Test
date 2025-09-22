from __future__ import print_function
import os
import torch
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torchvision
from torchvision import transforms
from torch.autograd import Variable
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_curve, roc_curve, auc, \
    cohen_kappa_score
import seaborn as sns
import pandas as pd
from itertools import cycle
from utils import *  # 假设包含jigsaw_generator, cosine_anneal_schedule等工具函数
import matplotlib.pyplot as plt
from matplotlib import font_manager
from tqdm import tqdm
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
from torchvision.datasets import ImageFolder
from PIL import Image
import os
from loss import NGCEandRCE
from tools import MixedCELoss

# 启用cudnn自动调优
cudnn.benchmark = True


def conf_penalty(outputs):
    outputs = outputs.clamp(min=1e-12)
    probs = torch.softmax(outputs, dim=1)
    return torch.mean(torch.sum(probs.log() * probs, dim=1))


class CLDataTransform(object):
    def __init__(self, transform_weak, transform_strong):
        self.transform_weak = transform_weak
        self.transform_strong = transform_strong

    def __call__(self, sample):
        x_w = self.transform_weak(sample)
        x_s = self.transform_strong(sample)
        return x_w, x_s


class SafeImageFolder(ImageFolder):
    def __getitem__(self, index):
        while True:
            try:
                return super().__getitem__(index)
            except (OSError, IOError):
                print(f"跳过损坏的文件: {self.imgs[index][0]}")
                index += 1


def cosine_warmup_schedule(t, nb_epoch, warmup_epochs, lr):
    nb_epoch = nb_epoch - warmup_epochs
    if t < warmup_epochs:
        return float(lr * (((t + 1) / warmup_epochs) ** 2) + 1e-7)
    else:
        t = min(0, t - warmup_epochs)
        cos_inner = np.pi * (t % (nb_epoch))  # t - 1 is used when t has 1-based indexing.
        cos_inner /= (nb_epoch)
        cos_out = np.cos(cos_inner) + 1

        return float((lr / 2) * cos_out)


# 测试/验证函数
def validate(net, criterion, testloader):
    net.eval()
    val_loss = 0
    correct = 0
    total = 0
    all_targets = []
    all_preds = []
    all_scores = []

    with torch.no_grad():
        for inputs, targets in tqdm(testloader, total=len(testloader)):
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            _, _, _, outputs = net(inputs)
            loss = criterion(outputs, targets)

            val_loss += loss.item()
            _, predicted = outputs.max(1)
            scores = torch.softmax(outputs, dim=1)

            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            all_targets.extend(targets.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_scores.extend(scores.cpu().numpy())

    # 计算各项指标
    val_acc = 100. * correct / total
    val_loss /= len(testloader)

    # 计算分类报告
    val_report = classification_report(all_targets, all_preds, output_dict=True)

    # 计算Kappa系数
    val_kappa = cohen_kappa_score(all_targets, all_preds)

    # 计算混淆矩阵
    conf_mat = confusion_matrix(all_targets, all_preds)

    # 计算宏观平均指标
    macro_avg = val_report['macro avg']
    val_precision = macro_avg['precision']
    val_recall = macro_avg['recall']
    val_f1 = macro_avg['f1-score']

    return {
        'val_acc': val_acc,
        'val_loss': val_loss,
        'val_precision': val_precision,
        'val_recall': val_recall,
        'val_f1': val_f1,
        'val_kappa': val_kappa,
        'confusion_matrix': conf_mat,
        'classification_report': val_report,
        'all_targets': all_targets,
        'all_preds': all_preds,
        'all_scores': all_scores
    }


# 训练函数
def train(nb_epoch, net, exp_dir, start_epoch, trainloader, valaloader):
    # 创建结果目录
    os.makedirs(exp_dir, exist_ok=True)

    # 数据加载
    print('==> Preparing data..')

    net = net.to(device)

    # 优化器和损失函数
    label_smoothing = 0.01
    CELoss = nn.CrossEntropyLoss(label_smoothing=label_smoothing).to(device)

    # CELoss = NGCEandRCE(1,0.1,768).to(device)
    # CELoss = MixedCELoss().to(device)
    """
    optimizer = optim.SGD([
        {'params': net.classifier_concat.parameters(), 'lr': 0.002},
        {'params': net.conv_block1.parameters(), 'lr': 0.002},
        {'params': net.classifier1.parameters(), 'lr': 0.002},
        {'params': net.conv_block2.parameters(), 'lr': 0.002},
        {'params': net.classifier2.parameters(), 'lr': 0.002},
        {'params': net.conv_block3.parameters(), 'lr': 0.002},
        {'params': net.classifier3.parameters(), 'lr': 0.002},
        {'params': net.features.parameters(), 'lr': 0.0002}
    ], momentum=0.9, weight_decay=5e-4)
    """
    optimizer = optim.AdamW([
        {'params': net.classifier_concat.parameters(), 'lr': 0.002},
        {'params': net.conv_block1.parameters(), 'lr': 0.002},
        {'params': net.classifier1.parameters(), 'lr': 0.002},
        {'params': net.conv_block2.parameters(), 'lr': 0.002},
        {'params': net.classifier2.parameters(), 'lr': 0.002},
        {'params': net.conv_block3.parameters(), 'lr': 0.002},
        {'params': net.classifier3.parameters(), 'lr': 0.002},
        {'params': net.features.parameters(), 'lr': 0.0002}
    ], weight_decay=5e-4)

    # 使用学习率预热
    from torch.optim.lr_scheduler import LambdaLR

    # warmup_scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: min(1.0, (epoch + 1) / warmup_epochs))

    # 训练历史记录
    history = {
        'epoch': [],
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': [],
        'val_kappa': []
    }

    max_val_acc = 0

    for epoch in range(start_epoch, nb_epoch):
        print(f'\nEpoch: {epoch}')
        net.train()
        train_loss = 0
        train_loss1 = 0
        train_loss2 = 0
        train_loss3 = 0
        train_loss4 = 0
        correct = 0
        total = 0

        # 学习率调整
        lr = [0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.0002]
        warmup_epochs = 5
        for nlr in range(len(optimizer.param_groups)):
            optimizer.param_groups[nlr]['lr'] = cosine_warmup_schedule(epoch, nb_epoch, warmup_epochs, lr[nlr])

        for batch_idx, ((inputs, inputs_s), targets) in enumerate(tqdm(trainloader)):
            if inputs.shape[0] < batch_size:
                continue
            inputs_s = inputs_s.to(device, non_blocking=True)
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            # 四步训练过程
            # Step 1
            optimizer.zero_grad()
            inputs1 = jigsaw_generator(inputs, 8)
            output_1, _, _, _ = net(inputs1)
            loss1 = CELoss(output_1, targets)
            loss1.backward()
            optimizer.step()

            # Step 2
            optimizer.zero_grad()
            inputs2 = jigsaw_generator(inputs, 4)
            _, output_2, _, _ = net(inputs2)
            loss2 = CELoss(output_2, targets)
            loss2.backward()
            optimizer.step()

            # Step 3
            optimizer.zero_grad()
            inputs3 = jigsaw_generator(inputs, 2)
            _, _, output_3, _ = net(inputs3)
            loss3 = CELoss(output_3, targets)
            loss3.backward()
            optimizer.step()

            # Step 4
            optimizer.zero_grad()
            _, _, _, output_concat = net(inputs)
            concat_loss = CELoss(output_concat, targets) * 2
            concat_loss.backward()
            optimizer.step()
            """            
            # Step 5
            optimizer.zero_grad()
            _, _, _, output_concat = net(inputs_s)
            concat_loss = CELoss(output_concat, targets) * 2
            penalty1 =  conf_penalty(output_concat)
            iloss =  concat_loss + penalty1* 0.5
            iloss.backward()
            optimizer.step()
            """

            # 统计信息
            _, predicted = output_concat.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            train_loss += (
                        loss1.detach().item() + loss2.detach().item() + loss3.detach().item() + concat_loss.detach().item())
            train_loss1 += loss1.item()
            train_loss2 += loss2.item()
            train_loss3 += loss3.item()
            train_loss4 += concat_loss.item()

        # 更新学习率调度器
        # warmup_scheduler.step()

        print(f'Batch: {batch_idx} | Loss1: {train_loss1 / (batch_idx + 1):.3f} | '
              f'Loss2: {train_loss2 / (batch_idx + 1):.3f} | Loss3: {train_loss3 / (batch_idx + 1):.3f} | '
              f'Loss_concat: {train_loss4 / (batch_idx + 1):.3f} | Total Loss: {train_loss / (batch_idx + 1)} | '
              f'Acc: {100. * correct / total:.2f}% ({correct}/{total})')

        # 记录训练指标
        train_acc = 100. * correct / total
        train_loss = train_loss / len(trainloader)

        # 验证
        val_metrics = validate(net, CELoss, valaloader)

        # 保存历史记录
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_metrics['val_loss'])
        history['val_acc'].append(val_metrics['val_acc'])
        history['val_precision'].append(val_metrics['val_precision'])
        history['val_recall'].append(val_metrics['val_recall'])
        history['val_f1'].append(val_metrics['val_f1'])
        history['val_kappa'].append(val_metrics['val_kappa'])

        # 打印本轮训练和验证指标
        print(f'\nEpoch {epoch} Summary:')
        print(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_metrics["val_loss"]:.4f} | Val Acc: {val_metrics["val_acc"]:.2f}%')
        print(
            f'Val Precision: {val_metrics["val_precision"]:.4f} | Val Recall: {val_metrics["val_recall"]:.4f} | Val F1: {val_metrics["val_f1"]:.4f}')
        print(f'Val Kappa: {val_metrics["val_kappa"]:.4f}')

        # 保存模型和指标
        if val_metrics['val_acc'] > max_val_acc:
            max_val_acc = val_metrics['val_acc']
            torch.save(net.state_dict(), os.path.join(exp_dir, 'best_model.pth'))

            # 保存验证指标
            np.save(os.path.join(exp_dir, 'best_val_metrics.npy'), val_metrics)

        torch.save(net.state_dict(), os.path.join(exp_dir, 'last_model.pth'))

        # 记录日志
        with open(os.path.join(exp_dir, 'log.txt'), 'a') as f:
            f.write(f'Epoch: {epoch}\n')
            f.write(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%\n')
            f.write(f'Val Loss: {val_metrics["val_loss"]:.4f} | Val Acc: {val_metrics["val_acc"]:.2f}%\n')
            f.write(
                f'Val Precision: {val_metrics["val_precision"]:.4f} | Val Recall: {val_metrics["val_recall"]:.4f} | Val F1: {val_metrics["val_f1"]:.4f}\n')
            f.write(f'Val Kappa: {val_metrics["val_kappa"]:.4f}\n')
            f.write('-' * 50 + '\n')

        # 绘制训练曲线
        if epoch % 5 == 0:  # 每5个epoch绘制一次
            plot_training_metrics(history, exp_dir)

    print(f'Training completed. Best validation accuracy: {max_val_acc:.2f}%')


def load_model(model_name, pretrain=False, require_grad=True, use_FFT=True, use_GSA=True, use_TBA=True):
    print('==> Building model..')
    if model_name == 'resnet50_pmg':
        net = resnet50(pretrained=pretrain)
        for param in net.parameters():
            param.requires_grad = require_grad
        net = Resnet_PMG(net, 512, 768)
    if model_name == 'resnet50_pmgr':
        net = resnet50(pretrained=pretrain)
        for param in net.parameters():
            param.requires_grad = require_grad
        net = Resnet_PMGR(net, 512, 768)
    elif model_name == 'convnext_base_pmg':
        net = convnext_features(pretrained=pretrain)
        for param in net.parameters():
            param.requires_grad = require_grad
        net = ConvNeXt_PMG(net, 512, 1000)
    elif model_name == 'resnet101_pmg_Neo':
        net = resnet101(pretrained=pretrain)
        for param in net.parameters():
            param.requires_grad = require_grad
        net = Resnet_PMG(net, 512, 1000)

    elif model_name == 'Treeformer_pmg':
        net = treeformer_n(use_FFT=use_FFT, use_GSA=use_GSA, use_TBA=use_TBA)
        net = PMG(net, 512, 1000)
    return net


# 新增数据集分割函数
import shutil
from sklearn.model_selection import train_test_split


def split_dataset(root_dir, train_dir='train', test_dir='val', train_ratio=0.8):
    """
    将数据集按类别分割成训练集和验证集（测试集）。

    参数:
    - root_dir: 原始数据集根目录（包含类别子文件夹）。
    - train_dir: 训练集输出目录。
    - test_dir: 测试集（验证集）输出目录。
    - train_ratio: 训练集比例（默认0.8，即80%）。
    """
    # 创建输出目录
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # 遍历每个类别子文件夹
    for class_name in os.listdir(root_dir):
        class_path = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_path):
            continue  # 跳过非目录文件

        # 获取该类别下的所有图像文件
        images = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]

        # 随机分割图像列表：80%训练，20%测试
        train_images, test_images = train_test_split(images, train_size=train_ratio, random_state=42, shuffle=True)

        # 创建训练集和测试集的类别子文件夹
        train_class_dir = os.path.join(train_dir, class_name)
        test_class_dir = os.path.join(test_dir, class_name)
        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(test_class_dir, exist_ok=True)

        # 复制训练集图像
        for img in train_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(train_class_dir, img)
            shutil.copy(src, dst)

        # 复制测试集图像
        for img in test_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(test_class_dir, img)
            shutil.copy(src, dst)

        print(f"类别 '{class_name}' 分割完成：训练集 {len(train_images)} 张，测试集 {len(test_images)} 张。")


# 定义可序列化的RGB转换函数（替换lambda以解决pickle问题）
def convert_to_rgb(image):
    return image.convert('RGB')


# 主程序
if __name__ == "__main__":
    import multiprocessing as mp

    mp.set_start_method('spawn')  # Windows下显式设置启动方法，稳定多进程

    # 设备设置
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    batch_size = 32  # 增加batch size以利用GPU并行性

    # 数据预处理（替换所有lambda为定义函数）
    transform_recrop = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.Lambda(convert_to_rgb),  # 使用def函数替换lambda
        transforms.RandomCrop(448, padding=8),
    ])

    transform_resize = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.Lambda(convert_to_rgb),  # 使用def函数替换lambda
    ])
    transform_train = transforms.Compose([
        # transforms.RandomChoice([transform_recrop,transform_resize],p=None),
        transform_recrop,
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        # torchvision.transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    transform_train_strong = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.Lambda(convert_to_rgb),  # 使用def函数替换lambda
        transforms.RandomCrop(448, padding=8),
        transforms.RandAugment(num_ops=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        torchvision.transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    test_transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize(size=448),
        torchvision.transforms.CenterCrop(size=448),
        transforms.Lambda(convert_to_rgb),  # 使用def函数替换lambda
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    # 使用更高效的数据加载方式
    num_workers = min(4, os.cpu_count())  # 根据CPU核心数设置合适的worker数量
    pin_memory = True if torch.cuda.is_available() else False
    pin_memory = False

    # 先进行数据集分割（假设原始数据集在 '../a/train' 目录下）
    original_dataset_dir = r'D:\AI\train400\webfg400_train\train'  # <-- 修改：原数据集路径，从相对'../a/train'改为绝对路径（请替换为实际路径）
    train_dir = r'D:\AI\split_train_400'  # <-- 修改：训练集路径，从相对'train'改为绝对路径（请替换为实际路径）
    val_dir = r'D:\AI\split_test_400'  # <-- 修改：测试集（验证集）路径，从相对'val'改为绝对路径（请替换为实际路径）
    if not (os.path.exists(train_dir) and os.path.exists(val_dir)):
        print("开始数据集分割...")
        split_dataset(original_dataset_dir, train_dir=train_dir, test_dir=val_dir, train_ratio=0.8)
        print("数据集分割完成！")
    else:
        print("训练集和验证集目录已存在，跳过分割。")

    trainset = SafeImageFolder(
        root=train_dir,
        transform=CLDataTransform(transform_train, transform_train_strong)
    )

    val_dataset = SafeImageFolder(
        root=val_dir,
        transform=transform_train
    )
    """
    dataset = SafeImageFolder(
        root=r'../a/train',
        transform=transform_train
    )

    # 定义拆分比例
    train_ratio = 0.9
    val_ratio = 1 - train_ratio
    train_size = int(train_ratio * len(dataset))
    val_size = len(dataset) - train_size

    # 随机拆分数据集
    trainset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])"""

    # 使用更高效的数据加载器
    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False
    )

    valaloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # 验证集不需要shuffle
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False
    )
    model_name = 'resnet101_pmg_Neo'
    # model_name = 'resnet50_pmg'
    net = load_model(model_name=model_name, pretrain=True, require_grad=False, use_FFT=True, use_GSA=True, use_TBA=True)

    # 如果要从检查点恢复
    # if os.path.exists("FFT_GSA_TBA/best_model.pth"):
    #     net.load_state_dict(torch.load("FFT_GSA_TBA/best_model.pth"))

    # 训练参数
    train(nb_epoch=100, net=net, exp_dir=model_name, start_epoch=0, trainloader=trainloader, valaloader=valaloader)