"""
UA-DETRAC Dataset helper module

Provides:
- `UADETRACDataset` : PyTorch Dataset for UA-DETRAC YOLO formatted data
- `load_uadetrac_dataset(path)` : convenience loader for train/val
- transforms for detection (simple resize that scales boxes)
- `collate_fn` : detection collate for DataLoader
- visualization and statistics helpers
- `extract_vehicle_crops` : save per-class crops for classification

Usage example:
    from uadetrac_dataset import load_uadetrac_dataset, visualize_detections
    train_ds, val_ds = load_uadetrac_dataset('./content/UA-DETRAC')
    visualize_detections(train_ds, num_samples=4)

"""
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import os
import math
import json

import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset
from torchvision import transforms as T


# Class mappings from the integration guide
UADETRAC_CLASSES = {
    0: 'others',
    1: 'car',
    2: 'bus',
    3: 'van',
    4: 'others'
}

UADETRAC_TO_TRAFFIC_MAPPING = {
    0: 'car',
    1: 'car',
    2: 'bus',
    3: 'van',
    4: 'truck'
}


def _list_images(folder: Path, exts=('.jpg', '.jpeg', '.png')) -> List[Path]:
    files = [p for p in folder.iterdir() if p.suffix.lower() in exts]
    files.sort()
    return files


class ResizeWithBoxes:
    """Resize image and scale bounding boxes accordingly.

    Args:
        size: (w, h) target size in pixels
    """

    def __init__(self, size: Tuple[int, int]):
        self.size = size

    def __call__(self, image: Image.Image, boxes: Optional[np.ndarray] = None):
        orig_w, orig_h = image.size
        target_w, target_h = self.size
        image = image.resize((target_w, target_h), Image.BILINEAR)

        if boxes is None:
            return image, None

        # boxes expected in xyxy pixel coordinates
        scale_x = target_w / orig_w
        scale_y = target_h / orig_h
        boxes = boxes.copy().astype(np.float32)
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale_x
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale_y
        return image, boxes


class UADETRACDataset(Dataset):
    """PyTorch dataset for UA-DETRAC arranged like in the guide.

    Expected structure under `root`:
      DETRAC_Upload/
        images/train/
        images/val/
        labels/train/
        labels/val/

    Labels are YOLO format per-line: class_id cx cy w h (normalized)
    """

    def __init__(self, root: str, split: str = 'train', transforms=None, img_size=(224, 224)):
        self.root = Path(root)
        self.split = split
        self.img_dir = self.root / 'DETRAC_Upload' / 'images' / split
        self.labels_dir = self.root / 'DETRAC_Upload' / 'labels' / split
        self.image_files = _list_images(self.img_dir)
        self.transforms = transforms
        self.img_size = img_size

    def __len__(self):
        return len(self.image_files)

    def _read_labels(self, label_path: Path, image_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        # Returns boxes (N,4) in xyxy pixel coords and labels (N,)
        boxes = []
        labels = []
        if not label_path.exists():
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

        w, h = image_size
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
                # convert normalized cx,cy,w,h to pixel xyxy
                x1 = (cx - bw / 2.0) * w
                y1 = (cy - bh / 2.0) * h
                x2 = (cx + bw / 2.0) * w
                y2 = (cy + bh / 2.0) * h
                # Clip
                x1 = max(0, min(w - 1, x1))
                y1 = max(0, min(h - 1, y1))
                x2 = max(0, min(w - 1, x2))
                y2 = max(0, min(h - 1, y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes.append([x1, y1, x2, y2])
                labels.append(cls_id)

        if len(boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

        return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)

    def __getitem__(self, idx: int):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert('RGB')
        orig_size = image.size  # (w,h)

        label_path = self.labels_dir / f"{img_path.stem}.txt"
        boxes, labels = self._read_labels(label_path, orig_size)

        # Apply resize transform that scales the boxes
        if self.transforms is None:
            # default: resize to img_size and convert to tensor
            resize = ResizeWithBoxes(self.img_size)
            image, boxes = resize(image, boxes)
            to_tensor = T.ToTensor()
            image = to_tensor(image)
        else:
            image, boxes = self.transforms(image, boxes)

        # Convert boxes to tensor in xyxy format, labels to tensor
        target = {
            'boxes': torch.from_numpy(boxes) if boxes is not None and len(boxes) else torch.zeros((0, 4), dtype=torch.float32),
            'labels': torch.from_numpy(labels) if labels is not None and len(labels) else torch.zeros((0,), dtype=torch.int64),
            'image_id': torch.tensor([idx])
        }

        return image, target


def collate_fn(batch):
    images = [b[0] for b in batch]
    targets = [b[1] for b in batch]
    images = torch.stack(images, dim=0)
    return images, targets


def load_uadetrac_dataset(root_path: str, img_size=(224, 224)):
    root = Path(root_path)
    if not root.exists():
        print(f"Dataset root not found: {root}")
        return None, None

    train = UADETRACDataset(str(root), split='train', img_size=img_size)
    val = UADETRACDataset(str(root), split='val', img_size=img_size)
    print('Loading UA-DETRAC Dataset...')
    print('=' * 70)
    print(f"Loaded {len(train)} images from train set")
    print(f"Loaded {len(val)} images from val set")
    print('=' * 70)
    return train, val


def _draw_boxes_pil(image: Image.Image, boxes: np.ndarray, labels: Optional[np.ndarray] = None, class_map=None):
    draw = ImageDraw.Draw(image)
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
        if labels is not None and i < len(labels):
            cls = int(labels[i])
            name = class_map.get(cls, str(cls)) if class_map else str(cls)
            draw.text((x1 + 3, y1 + 3), name, fill=(255, 255, 0))


def visualize_detections(dataset: UADETRACDataset, num_samples: int = 4, save_path: Optional[str] = None):
    n = min(num_samples, len(dataset))
    cols = n
    fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))
    if cols == 1:
        axes = [axes]

    for i in range(n):
        img, target = dataset[i]
        # img is tensor CxHxW
        img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        boxes = target['boxes'].cpu().numpy()
        labels = target['labels'].cpu().numpy() if len(target['labels']) else None

        pil = Image.fromarray(img_np)
        _draw_boxes_pil(pil, boxes, labels, UADETRAC_CLASSES)

        axes[i].imshow(pil)
        axes[i].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Saved visualization to {save_path}")
    plt.show()


def analyze_dataset_statistics(dataset: UADETRACDataset, save_path: Optional[str] = None):
    total_images = len(dataset)
    imgs_with_vehicles = 0
    total_vehicles = 0
    counter = {}

    for i in range(total_images):
        _, target = dataset[i]
        labels = target['labels'].cpu().numpy()
        if len(labels) > 0:
            imgs_with_vehicles += 1
        total_vehicles += len(labels)
        for l in labels:
            counter[int(l)] = counter.get(int(l), 0) + 1

    avg = total_vehicles / total_images if total_images else 0

    print('=' * 70)
    print('DATASET STATISTICS')
    print('=' * 70)
    print(f"Total Images: {total_images}")
    print(f"Images with Vehicles: {imgs_with_vehicles}")
    print(f"Total Vehicles Detected: {total_vehicles}")
    print(f"Average Vehicles per Image: {avg:.2f}")
    print('\nVehicle Distribution:')

    labels_sorted = sorted(counter.items(), key=lambda x: x[0])
    names = []
    counts = []
    for k, v in labels_sorted:
        name = UADETRAC_CLASSES.get(k, str(k))
        names.append(name)
        counts.append(v)
        print(f"  {name}: {v}")

    if save_path:
        plt.figure(figsize=(8, 4))
        plt.bar(names, counts)
        plt.title('Vehicle distribution')
        plt.savefig(save_path)
        print(f"Saved statistics plot to {save_path}")


def extract_vehicle_crops(dataset: UADETRACDataset, output_dir: str = './vehicle_crops'):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # prepare per-class dirs
    classes = sorted(set(UADETRAC_TO_TRAFFIC_MAPPING.values()))
    for c in classes:
        (out / c).mkdir(parents=True, exist_ok=True)

    for idx in range(len(dataset)):
        # read raw image path from dataset
        img_path = dataset.image_files[idx]
        image = Image.open(img_path).convert('RGB')
        orig_w, orig_h = image.size

        label_path = dataset.labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue

        with open(label_path, 'r') as f:
            for i, line in enumerate(f.readlines()):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                class_id = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = int((cx - bw / 2.0) * orig_w)
                y1 = int((cy - bh / 2.0) * orig_h)
                x2 = int((cx + bw / 2.0) * orig_w)
                y2 = int((cy + bh / 2.0) * orig_h)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(orig_w, x2)
                y2 = min(orig_h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = image.crop((x1, y1, x2, y2))
                traffic_class = UADETRAC_TO_TRAFFIC_MAPPING.get(class_id, 'others')
                save_path = out / traffic_class / f"{img_path.stem}_{i}.jpg"
                crop.save(save_path)

        if (idx + 1) % 1000 == 0:
            print(f"Processed {idx + 1} images...")

    print('✅ Vehicle crops extracted!')


if __name__ == '__main__':
    # Quick smoke test when run directly (won't error if dataset missing)
    ds_root = Path('./content/UA-DETRAC')
    if ds_root.exists():
        tr, va = load_uadetrac_dataset(str(ds_root))
        if tr is not None and len(tr) > 0:
            visualize_detections(tr, num_samples=2)
            analyze_dataset_statistics(tr)
    else:
        print('UA-DETRAC path not found; import succeeded.')
