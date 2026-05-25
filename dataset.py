import random
import string
import os
import math
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np
import torch
from torch.utils.data import Dataset


def generate_captcha(width=160, height=60, font_size=36, num_chars=4):
    chars = ''.join(random.choices(string.digits, k=num_chars))

    bg_color = (
        random.randint(200, 255),
        random.randint(200, 255),
        random.randint(200, 255)
    )
    img = Image.new('RGB', (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    font_paths = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/times.ttf",
        "C:/Windows/Fonts/verdana.ttf",
        "C:/Windows/Fonts/georgia.ttf",
        "C:/Windows/Fonts/comic.ttf",
    ]
    font = None
    for fp in font_paths:
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, font_size)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()

    char_width = width / num_chars
    for i, ch in enumerate(chars):
        x = i * char_width + random.randint(-8, 8)
        y = random.randint(-8, 12)
        color = (random.randint(0, 120), random.randint(0, 120), random.randint(0, 120))
        draw.text((x, y), ch, font=font, fill=color)

    for _ in range(random.randint(3, 8)):
        x1 = random.randint(0, width)
        y1 = random.randint(0, height)
        x2 = random.randint(0, width)
        y2 = random.randint(0, height)
        line_color = (
            random.randint(100, 220),
            random.randint(100, 220),
            random.randint(100, 220)
        )
        draw.line([(x1, y1), (x2, y2)], fill=line_color, width=random.randint(1, 2))

    for _ in range(random.randint(2, 4)):
        x1 = random.randint(0, width)
        y1 = random.randint(0, height)
        x2 = random.randint(0, width)
        y2 = random.randint(0, height)
        x3 = random.randint(0, width)
        y3 = random.randint(0, height)
        curve_color = (
            random.randint(100, 200),
            random.randint(100, 200),
            random.randint(100, 200)
        )
        for t in range(0, 100, 2):
            t_norm = t / 100.0
            x = (1 - t_norm) ** 2 * x1 + 2 * (1 - t_norm) * t_norm * x2 + t_norm ** 2 * x3
            y = (1 - t_norm) ** 2 * y1 + 2 * (1 - t_norm) * t_norm * y2 + t_norm ** 2 * y3
            draw.point((int(x), int(y)), fill=curve_color)

    for _ in range(random.randint(50, 120)):
        x = random.randint(0, width - 1)
        y = random.randint(0, height - 1)
        dot_color = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255)
        )
        draw.point((x, y), fill=dot_color)

    for _ in range(random.randint(5, 15)):
        x = random.randint(0, width - 5)
        y = random.randint(0, height - 5)
        r = random.randint(1, 3)
        draw.ellipse([x, y, x + r, y + r], outline=(
            random.randint(50, 200),
            random.randint(50, 200),
            random.randint(50, 200)
        ))

    if random.random() < 0.3:
        img = img.filter(ImageFilter.BLUR)

    if random.random() < 0.5:
        img = img.rotate(random.uniform(-5, 5), Image.BILINEAR, expand=False, fillcolor=bg_color)

    return img, chars


def get_train_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((60, 160)),
        transforms.RandomApply([
            transforms.RandomAffine(
                degrees=3,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
                shear=5,
                fill=255
            )
        ], p=0.5),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0.5),
    ])


def get_val_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((60, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])


class CaptchaDataset(Dataset):
    def __init__(self, num_samples=10000, width=160, height=60, num_chars=4, transform=None):
        self.num_samples = num_samples
        self.width = width
        self.height = height
        self.num_chars = num_chars
        self.transform = transform
        self.data = []
        for _ in range(num_samples):
            img, label = generate_captcha(width, height, num_chars=num_chars)
            self.data.append((img, label))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        img, label = self.data[idx]
        img = img.copy()
        if self.transform:
            img = self.transform(img)
        target = torch.tensor([int(c) for c in label], dtype=torch.long)
        return img, target