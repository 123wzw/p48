import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
import argparse

from dataset import CaptchaDataset, get_train_transform, get_val_transform
from model import CaptchaCNN


def train(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in dataloader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        loss = 0
        for i, out in enumerate(outputs):
            loss += criterion(out, targets[:, i])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        preds = model.predict(images)
        correct += (preds == targets).all(dim=1).sum().item()
        total += images.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)

            loss = 0
            for i, out in enumerate(outputs):
                loss += criterion(out, targets[:, i])

            running_loss += loss.item() * images.size(0)

            preds = model.predict(images)
            correct += (preds == targets).all(dim=1).sum().item()
            total += images.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def plot_loss(train_losses, val_losses, save_path):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_losses) + 1), train_losses, label='Train Loss', marker='o')
    plt.plot(range(1, len(val_losses) + 1), val_losses, label='Validation Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f'Loss曲线已保存到 {save_path}')


def plot_acc(train_accs, val_accs, save_path):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_accs) + 1), train_accs, label='Train Acc', marker='o')
    plt.plot(range(1, len(val_accs) + 1), val_accs, label='Validation Acc', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f'Accuracy曲线已保存到 {save_path}')


def main():
    parser = argparse.ArgumentParser(description='训练验证码识别CNN模型')
    parser.add_argument('--num_samples', type=int, default=30000, help='生成的样本数量')
    parser.add_argument('--batch_size', type=int, default=64, help='批大小')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--num_workers', type=int, default=0, help='数据加载线程数')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='模型保存目录')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心轮数')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    train_transform = get_train_transform()
    val_transform = get_val_transform()

    print('正在生成训练数据集...')
    train_dataset = CaptchaDataset(
        num_samples=int(args.num_samples * 0.8),
        transform=train_transform
    )
    print(f'训练集: {len(train_dataset)} 个样本')

    print('正在生成验证数据集...')
    val_dataset = CaptchaDataset(
        num_samples=int(args.num_samples * 0.2),
        transform=val_transform
    )
    print(f'验证集: {len(val_dataset)} 个样本')

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers
    )

    model = CaptchaCNN(num_chars=4, num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0

    print('开始训练...')
    for epoch in range(args.epochs):
        train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f'Epoch [{epoch+1}/{args.epochs}] '
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} | '
              f'LR: {scheduler.get_last_lr()[0]:.6f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            best_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, best_path)
            print(f'  已保存最佳模型 (val_loss={val_loss:.4f}, val_acc={val_acc:.4f})')
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f'早停触发：验证损失连续 {args.patience} 轮未下降，停止训练')
                break

    last_path = os.path.join(args.save_dir, 'last_model.pth')
    torch.save({
        'epoch': len(train_losses),
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
    }, last_path)
    print(f'已保存最终模型到 {last_path}')

    plot_loss(train_losses, val_losses, os.path.join(args.save_dir, 'loss_curve.png'))
    plot_acc(train_accs, val_accs, os.path.join(args.save_dir, 'acc_curve.png'))

    print(f'训练完成! 最佳模型: val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.4f}')


if __name__ == '__main__':
    main()