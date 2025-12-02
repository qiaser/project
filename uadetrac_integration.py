# UA-DETRAC Dataset Integration for Traffic Signal DRL Project
# This script contains the activated code from the integration guide
# You can run this script directly or copy the code into your Jupyter notebook

# Core Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Computer Vision
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Deep Learning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms, models

# Utilities
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm
import time
import json
import random

# Set seeds
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
print(f'PyTorch: {torch.__version__}')


# ============================================================================
# CONFIGURATION
# ============================================================================

class TrafficConfig:
    # Dataset paths
    DATA_DIR = Path('./traffic_data')
    VEHICLE_DATA_DIR = DATA_DIR / 'vehicles'
    VIDEO_DATA_DIR = DATA_DIR / 'videos'
    
    # UA-DETRAC Dataset path
    UADETRAC_ROOT = Path('./content/UA-DETRAC')
    
    # Vehicle classes (Pakistani context)
    VEHICLE_CLASSES = ['car', 'bus', 'motorcycle', 'truck', 'rickshaw', 'van']
    NUM_VEHICLE_CLASSES = len(VEHICLE_CLASSES)
    
    # Vehicle priority weights
    VEHICLE_WEIGHTS = {
        'motorcycle': 0.5,
        'rickshaw': 0.7,
        'car': 1.0,
        'van': 1.5,
        'bus': 3.0,
        'truck': 2.5
    }
    
    # CNN Model parameters
    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 30
    
    # Traffic Signal parameters
    MIN_GREEN_TIME = 10
    MAX_GREEN_TIME = 120
    YELLOW_TIME = 3
    ALL_RED_TIME = 2
    NUM_LANES = 4
    
    # DRL parameters
    STATE_SIZE = 24
    ACTION_SIZE = 8
    SIGNAL_PHASES = list(range(8))
    GAMMA = 0.95
    EPSILON_START = 1.0
    EPSILON_MIN = 0.01
    EPSILON_DECAY = 0.995
    MEMORY_SIZE = 10000
    
    # Save paths
    MODEL_SAVE_PATH = Path('./models/traffic')
    RESULTS_SAVE_PATH = Path('./results/traffic')
    
    MODEL_SAVE_PATH.mkdir(parents=True, exist_ok=True)
    RESULTS_SAVE_PATH.mkdir(parents=True, exist_ok=True)

config = TrafficConfig()
print("Traffic Configuration loaded!")
print(f"Vehicle Classes: {config.VEHICLE_CLASSES}")


# ============================================================================
# UA-DETRAC DATASET CLASS
# ============================================================================

class UADETRACDataset(Dataset):
    """
    UA-DETRAC Dataset Loader
    
    Dataset Structure:
    content/
      UA-DETRAC/
        DETRAC_Upload/
          images/
            train/
              MVI_20011_img00001.jpg
            val/
          labels/
            train/
              MVI_20011_img00001.txt  (YOLO format)
            val/
    
    Label Format (YOLO):
    class_id center_x center_y width height (normalized 0-1)
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Path to UA-DETRAC directory (e.g., './content/UA-DETRAC')
            split: 'train' or 'val'
            transform: Albumentations transforms
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        
        # Paths
        self.images_dir = self.root_dir / 'DETRAC_Upload' / 'images' / split
        self.labels_dir = self.root_dir / 'DETRAC_Upload' / 'labels' / split
        
        # Get all image files
        self.image_files = sorted(list(self.images_dir.glob('*.jpg')))
        
        print(f"Loaded {len(self.image_files)} images from {split} set")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load labels (YOLO format)
        label_path = self.labels_dir / f"{img_path.stem}.txt"
        
        boxes = []
        labels = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    # Parse YOLO format: class_id center_x center_y width height
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        center_x = float(parts[1])
                        center_y = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        boxes.append([center_x, center_y, width, height])
                        labels.append(class_id)
        
        # Convert to numpy arrays
        boxes = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        labels = np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)
        
        # Apply transforms
        if self.transform:
            # Albumentations expects bbox format: [x_min, y_min, x_max, y_max]
            # Convert from YOLO (center_x, center_y, w, h) to (x_min, y_min, x_max, y_max)
            h, w = image.shape[:2]
            if len(boxes) > 0:
                bboxes_pascal = []
                for box in boxes:
                    cx, cy, bw, bh = box
                    x_min = (cx - bw/2) * w
                    y_min = (cy - bh/2) * h
                    x_max = (cx + bw/2) * w
                    y_max = (cy + bh/2) * h
                    bboxes_pascal.append([x_min, y_min, x_max, y_max])
                
                transformed = self.transform(
                    image=image,
                    bboxes=bboxes_pascal,
                    labels=labels
                )
                image = transformed['image']
                boxes = transformed['bboxes']
                labels = transformed['labels']
        
        return image, {'boxes': boxes, 'labels': labels}


def collate_fn(batch):
    """
    Custom collate function for DataLoader
    Handles variable number of bounding boxes per image
    """
    images = []
    targets = []
    
    for img, target in batch:
        images.append(img)
        targets.append(target)
    
    images = torch.stack(images, 0)
    
    return images, targets


# UA-DETRAC class mapping
UADETRAC_CLASSES = {
    0: 'others',      # Background or unknown
    1: 'car',
    2: 'bus',
    3: 'van',
    4: 'others',      # Could be trucks or other vehicles
}

# Map to our traffic system classes
UADETRAC_TO_TRAFFIC_MAPPING = {
    0: 'car',         # Default to car for others
    1: 'car',
    2: 'bus',
    3: 'van',
    4: 'truck',       # Map others to truck
}

print("UA-DETRAC Dataset class created!")


# ============================================================================
# DATA TRANSFORMS
# ============================================================================

# Training transforms with bounding box support
train_transforms_detection = A.Compose([
    A.Resize(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.ColorJitter(p=0.3),
    A.GaussNoise(p=0.2),
    A.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    ToTensorV2()
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

# Validation transforms
val_transforms_detection = A.Compose([
    A.Resize(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]),
    A.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    ToTensorV2()
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

# For classification only (cropped vehicles)
classification_transforms = A.Compose([
    A.Resize(224, 224),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    ToTensorV2()
])

print("Transforms for UA-DETRAC created!")


# ============================================================================
# DATASET LOADING AND VISUALIZATION FUNCTIONS
# ============================================================================

def load_uadetrac_dataset(root_dir='./content/UA-DETRAC'):
    """
    Load UA-DETRAC dataset
    
    Args:
        root_dir: Path to UA-DETRAC directory
    
    Returns:
        train_dataset, val_dataset
    """
    print("Loading UA-DETRAC Dataset...")
    print("="*70)
    
    # Check if dataset exists
    dataset_path = Path(root_dir)
    if not dataset_path.exists():
        print(f"⚠️  Dataset not found at: {root_dir}")
        print("\nPlease organize your dataset as:")
        print("  content/")
        print("    UA-DETRAC/")
        print("      DETRAC_Upload/")
        print("        images/")
        print("          train/")
        print("          val/")
        print("        labels/")
        print("          train/")
        print("          val/")
        return None, None
    
    # Create datasets
    train_dataset = UADETRACDataset(
        root_dir=root_dir,
        split='train',
        transform=train_transforms_detection
    )
    
    val_dataset = UADETRACDataset(
        root_dir=root_dir,
        split='val',
        transform=val_transforms_detection
    )
    
    print(f"✅ Training images: {len(train_dataset)}")
    print(f"✅ Validation images: {len(val_dataset)}")
    print("="*70)
    
    return train_dataset, val_dataset


def visualize_detections(dataset, num_samples=4):
    """
    Visualize sample images with bounding boxes from UA-DETRAC
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    # Get random samples
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    for idx, ax in zip(indices, axes):
        # Get image without transforms for visualization
        img_path = dataset.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load labels
        label_path = dataset.labels_dir / f"{img_path.stem}.txt"
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        center_x = float(parts[1])
                        center_y = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # Convert YOLO to pixel coordinates
                        h, w = image.shape[:2]
                        x_min = int((center_x - width/2) * w)
                        y_min = int((center_y - height/2) * h)
                        x_max = int((center_x + width/2) * w)
                        y_max = int((center_y + height/2) * h)
                        
                        # Draw bounding box
                        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                        
                        # Add label
                        class_name = UADETRAC_CLASSES.get(class_id, 'unknown')
                        cv2.putText(image, class_name, (x_min, y_min-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        ax.imshow(image)
        ax.axis('off')
        ax.set_title(f"Sample {idx}: {img_path.name}")
    
    plt.suptitle('UA-DETRAC Dataset Samples with Annotations', fontsize=16)
    plt.tight_layout()
    plt.savefig(config.RESULTS_SAVE_PATH / 'uadetrac_samples.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_dataset_statistics(dataset):
    """
    Analyze and display dataset statistics
    """
    print("\n" + "="*70)
    print("DATASET STATISTICS")
    print("="*70)
    
    total_vehicles = 0
    class_counts = {i: 0 for i in range(5)}
    images_with_vehicles = 0
    
    for idx in range(len(dataset)):
        label_path = dataset.labels_dir / f"{dataset.image_files[idx].stem}.txt"
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                lines = f.readlines()
                if lines:
                    images_with_vehicles += 1
                    
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        class_counts[class_id] += 1
                        total_vehicles += 1
    
    print(f"\nTotal Images: {len(dataset)}")
    print(f"Images with Vehicles: {images_with_vehicles}")
    print(f"Total Vehicles Detected: {total_vehicles}")
    print(f"Average Vehicles per Image: {total_vehicles/len(dataset):.2f}")
    
    print("\nVehicle Distribution:")
    for class_id, count in class_counts.items():
        class_name = UADETRAC_CLASSES.get(class_id, 'unknown')
        percentage = (count / total_vehicles * 100) if total_vehicles > 0 else 0
        print(f"  {class_name}: {count} ({percentage:.2f}%)")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart
    class_names = [UADETRAC_CLASSES.get(i, 'unknown') for i in range(5)]
    counts = [class_counts[i] for i in range(5)]
    
    axes[0].bar(class_names, counts, color='steelblue')
    axes[0].set_xlabel('Vehicle Type')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Vehicle Type Distribution')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Pie chart
    axes[1].pie([c for c in counts if c > 0], 
                labels=[class_names[i] for i, c in enumerate(counts) if c > 0],
                autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Vehicle Type Percentage')
    
    plt.tight_layout()
    plt.savefig(config.RESULTS_SAVE_PATH / 'dataset_statistics.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("="*70)

print("Dataset loading and visualization functions created!")


# ============================================================================
# MAIN EXECUTION - LOAD AND VISUALIZE DATASET
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("EXECUTING UA-DETRAC DATASET INTEGRATION")
    print("="*70 + "\n")
    
    # Load UA-DETRAC dataset
    # Update the path below if your dataset is in a different location
    train_dataset, val_dataset = load_uadetrac_dataset('./content/UA-DETRAC')
    
    if train_dataset is not None:
        # Visualize sample images with bounding boxes
        print("\n📊 Visualizing sample images...")
        visualize_detections(train_dataset, num_samples=4)
        
        # Analyze dataset statistics
        print("\n📈 Analyzing dataset statistics...")
        analyze_dataset_statistics(train_dataset)
        
        # Create DataLoaders
        print("\n🔄 Creating DataLoaders...")
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=2,
            collate_fn=collate_fn
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_fn
        )
        
        print(f"\n✅ DataLoaders created!")
        print(f"   Train batches: {len(train_loader)}")
        print(f"   Val batches: {len(val_loader)}")
        
        print("\n" + "="*70)
        print("✅ UA-DETRAC INTEGRATION COMPLETE!")
        print("="*70)
        print("\nNext steps:")
        print("1. Extract vehicle crops for classification")
        print("2. Train vehicle classifier")
        print("3. Integrate with traffic environment")
        print("4. Train DRL agent")
    else:
        print("⚠️  Dataset not loaded. Please check the dataset path.")
