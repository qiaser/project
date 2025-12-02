#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Adaptive Traffic Signal Control using Deep Reinforcement Learning
FA24_RCS_009 - Sabghat Ullah Khan

INTEGRATED VERSION with UA-DETRAC Dataset Support

This script combines:
1. Traffic Signal DRL Project (original notebook)
2. UA-DETRAC Dataset Integration
3. Utility Functions

You can:
- Run this script directly
- Convert to Jupyter notebook using: jupyter nbconvert --to notebook traffic_signal_drl_integrated.py
- Copy sections into your existing notebook
"""

# ============================================================================
# PART 1: IMPORTS AND SETUP
# ============================================================================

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

# Reinforcement Learning
import gym
from collections import deque, namedtuple
import random

# Utilities
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm
import time
import json

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
print(f'PyTorch: {torch.__version__}')


# ============================================================================
# PART 2: CONFIGURATION
# ============================================================================

class TrafficConfig:
    """Configuration for Traffic Signal DRL System with UA-DETRAC Support"""
    
    # Dataset paths
    DATA_DIR = Path('./traffic_data')
    VEHICLE_DATA_DIR = DATA_DIR / 'vehicles'
    VIDEO_DATA_DIR = DATA_DIR / 'videos'
    
    # UA-DETRAC Dataset path
    UADETRAC_ROOT = Path('./content/UA-DETRAC')
    
    # Vehicle classes (Pakistani context)
    VEHICLE_CLASSES = ['car', 'bus', 'motorcycle', 'truck', 'rickshaw', 'van']
    NUM_VEHICLE_CLASSES = len(VEHICLE_CLASSES)
    
    # Vehicle priority weights (for signal optimization)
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
print("✅ Traffic Configuration loaded!")


# ============================================================================
# PART 3: UA-DETRAC DATASET INTEGRATION
# ============================================================================

# UA-DETRAC class mapping
UADETRAC_CLASSES = {
    0: 'others',
    1: 'car',
    2: 'bus',
    3: 'van',
    4: 'others',
}

# Map to traffic system classes
UADETRAC_TO_TRAFFIC_MAPPING = {
    0: 'car',
    1: 'car',
    2: 'bus',
    3: 'van',
    4: 'truck',
}


class UADETRACDataset(Dataset):
    """
    UA-DETRAC Dataset Loader for Traffic Signal DRL Project
    
    Loads images and YOLO format labels from UA-DETRAC dataset
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        
        # Paths
        self.images_dir = self.root_dir / 'DETRAC_Upload' / 'images' / split
        self.labels_dir = self.root_dir / 'DETRAC_Upload' / 'labels' / split
        
        # Get all image files
        self.image_files = sorted(list(self.images_dir.glob('*.jpg')))
        
        print(f"✅ Loaded {len(self.image_files)} images from {split} set")
    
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
    """Custom collate function for variable number of bounding boxes"""
    images = []
    targets = []
    
    for img, target in batch:
        images.append(img)
        targets.append(target)
    
    images = torch.stack(images, 0)
    return images, targets


# Data Transforms
train_transforms_detection = A.Compose([
    A.Resize(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.ColorJitter(p=0.3),
    A.GaussNoise(p=0.2),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

val_transforms_detection = A.Compose([
    A.Resize(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

classification_transforms = A.Compose([
    A.Resize(224, 224),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

print("✅ UA-DETRAC Dataset class and transforms created!")


# ============================================================================
# PART 4: DATASET UTILITY FUNCTIONS
# ============================================================================

def load_uadetrac_dataset(root_dir='./content/UA-DETRAC'):
    """Load UA-DETRAC dataset"""
    print("\n" + "="*70)
    print("LOADING UA-DETRAC DATASET")
    print("="*70)
    
    dataset_path = Path(root_dir)
    if not dataset_path.exists():
        print(f"⚠️  Dataset not found at: {root_dir}")
        return None, None
    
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
    """Visualize sample images with bounding boxes"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    for idx, ax in zip(indices, axes):
        img_path = dataset.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        label_path = dataset.labels_dir / f"{img_path.stem}.txt"
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        center_x, center_y, width, height = map(float, parts[1:])
                        
                        h, w = image.shape[:2]
                        x_min = int((center_x - width/2) * w)
                        y_min = int((center_y - height/2) * h)
                        x_max = int((center_x + width/2) * w)
                        y_max = int((center_y + height/2) * h)
                        
                        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                        class_name = UADETRAC_CLASSES.get(class_id, 'unknown')
                        cv2.putText(image, class_name, (x_min, y_min-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        ax.imshow(image)
        ax.axis('off')
        ax.set_title(f"Sample {idx}")
    
    plt.suptitle('UA-DETRAC Dataset Samples', fontsize=16)
    plt.tight_layout()
    plt.savefig(config.RESULTS_SAVE_PATH / 'uadetrac_samples.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_dataset_statistics(dataset):
    """Analyze and display dataset statistics"""
    print("\n" + "="*70)
    print("DATASET STATISTICS")
    print("="*70)
    
    total_vehicles = 0
    class_counts = {i: 0 for i in range(5)}
    images_with_vehicles = 0
    
    for idx in tqdm(range(len(dataset)), desc="Analyzing"):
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
    
    class_names = [UADETRAC_CLASSES.get(i, 'unknown') for i in range(5)]
    counts = [class_counts[i] for i in range(5)]
    
    axes[0].bar(class_names, counts, color='steelblue')
    axes[0].set_xlabel('Vehicle Type')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Vehicle Type Distribution')
    axes[0].tick_params(axis='x', rotation=45)
    
    axes[1].pie([c for c in counts if c > 0], 
                labels=[class_names[i] for i, c in enumerate(counts) if c > 0],
                autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Vehicle Type Percentage')
    
    plt.tight_layout()
    plt.savefig(config.RESULTS_SAVE_PATH / 'dataset_statistics.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("="*70)


def extract_vehicle_crops(dataset, output_dir='./vehicle_crops', max_images=None):
    """Extract individual vehicle crops for classification training"""
    output_path = Path(output_dir)
    
    for class_name in config.VEHICLE_CLASSES:
        (output_path / class_name).mkdir(parents=True, exist_ok=True)
    
    stats = {class_name: 0 for class_name in config.VEHICLE_CLASSES}
    total_images = len(dataset) if max_images is None else min(max_images, len(dataset))
    
    print(f"\nExtracting vehicle crops from {total_images} images...")
    
    for idx in tqdm(range(total_images), desc="Extracting"):
        img_path = dataset.image_files[idx]
        image = cv2.imread(str(img_path))
        
        if image is None:
            continue
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        label_path = dataset.labels_dir / f"{img_path.stem}.txt"
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for i, line in enumerate(f.readlines()):
                    parts = line.strip().split()
                    if len(parts) == 5:
                        try:
                            class_id = int(parts[0])
                            center_x, center_y, width, height = map(float, parts[1:])
                            
                            x1 = int((center_x - width/2) * w)
                            y1 = int((center_y - height/2) * h)
                            x2 = int((center_x + width/2) * w)
                            y2 = int((center_y + height/2) * h)
                            
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(w, x2), min(h, y2)
                            
                            if (x2 - x1) < 20 or (y2 - y1) < 20:
                                continue
                            
                            crop = image[y1:y2, x1:x2]
                            
                            if crop.size > 0:
                                traffic_class = UADETRAC_TO_TRAFFIC_MAPPING.get(class_id, 'car')
                                save_path = output_path / traffic_class / f"{img_path.stem}_{i}.jpg"
                                cv2.imwrite(str(save_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                                stats[traffic_class] += 1
                        except Exception:
                            continue
    
    print("\n✅ Extraction complete!")
    print(f"\nTotal crops extracted:")
    for class_name, count in stats.items():
        print(f"  {class_name:15s}: {count:,}")
    print(f"  {'TOTAL':15s}: {sum(stats.values()):,}")
    
    return stats


print("✅ Dataset utility functions created!")


# ============================================================================
# PART 5: VEHICLE DETECTION AND CLASSIFICATION
# ============================================================================

class VehicleClassifier(nn.Module):
    """CNN for vehicle type classification"""
    
    def __init__(self, num_classes=6, pretrained=True):
        super(VehicleClassifier, self).__init__()
        
        self.backbone = models.resnet34(pretrained=pretrained)
        num_features = self.backbone.fc.in_features
        
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)


class VehicleDetector:
    """Vehicle detection and classification wrapper"""
    
    def __init__(self, classifier_model):
        self.classifier = classifier_model
        self.classifier.eval()
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )
    
    def detect_vehicles(self, frame, transform):
        """Detect and classify vehicles in a frame"""
        fg_mask = self.bg_subtractor.apply(frame)
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 500:
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            vehicle_img = frame[y:y+h, x:x+w]
            
            vehicle_class, confidence = self.classify_vehicle(vehicle_img, transform)
            
            detections.append({
                'bbox': (x, y, w, h),
                'class': vehicle_class,
                'confidence': confidence
            })
        
        return detections
    
    def classify_vehicle(self, vehicle_img, transform):
        """Classify a single vehicle image"""
        if vehicle_img.size == 0:
            return 'unknown', 0.0
        
        vehicle_img_rgb = cv2.cvtColor(vehicle_img, cv2.COLOR_BGR2RGB)
        augmented = transform(image=vehicle_img_rgb)
        img_tensor = augmented['image'].unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = self.classifier(img_tensor)
            probs = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probs, 1)
        
        vehicle_class = config.VEHICLE_CLASSES[predicted.item()]
        return vehicle_class, confidence.item()


print("✅ Vehicle detection and classification models created!")


# ============================================================================
# PART 6: TRAFFIC ENVIRONMENT SIMULATION
# ============================================================================

class TrafficIntersection:
    """Simulates a 4-way traffic intersection"""
    
    def __init__(self, config):
        self.config = config
        self.num_lanes = config.NUM_LANES
        self.vehicle_classes = config.VEHICLE_CLASSES
        self.reset()
    
    def reset(self):
        self.vehicle_counts = np.zeros((self.num_lanes, len(self.vehicle_classes)), dtype=np.int32)
        self.waiting_times = np.zeros((self.num_lanes, len(self.vehicle_classes)), dtype=np.float32)
        self.current_phase = 0
        self.phase_timer = 0
        self.total_waiting_time = 0
        self.total_vehicles_passed = 0
        return self.get_state()
    
    def get_state(self):
        state = np.concatenate([
            self.vehicle_counts.flatten(),
            self.waiting_times.flatten() / 100.0
        ])
        return state
    
    def add_vehicles(self, lane_id, detections):
        for detection in detections:
            vehicle_class = detection['class']
            if vehicle_class in self.vehicle_classes:
                class_idx = self.vehicle_classes.index(vehicle_class)
                self.vehicle_counts[lane_id, class_idx] += 1
    
    def step(self, action, time_step=1.0):
        self.current_phase = action
        
        for lane in range(self.num_lanes):
            if self.is_green(lane):
                passed = self.process_green_lane(lane, time_step)
                self.total_vehicles_passed += passed
            else:
                self.waiting_times[lane] += time_step
        
        reward = self.calculate_reward()
        next_state = self.get_state()
        done = False
        
        info = {
            'total_vehicles': np.sum(self.vehicle_counts),
            'avg_waiting_time': np.mean(self.waiting_times),
            'vehicles_passed': self.total_vehicles_passed
        }
        
        return next_state, reward, done, info
    
    def is_green(self, lane_id):
        phase_patterns = [
            [0, 2], [1, 3], [0], [1], [2], [3], [0, 1], [2, 3]
        ]
        return lane_id in phase_patterns[self.current_phase]
    
    def process_green_lane(self, lane_id, time_step):
        vehicles_passed = 0
        
        for class_idx, vehicle_class in enumerate(self.vehicle_classes):
            count = self.vehicle_counts[lane_id, class_idx]
            if count > 0:
                passing_rate = {
                    'motorcycle': 2.0, 'rickshaw': 1.5, 'car': 1.0,
                    'van': 0.8, 'bus': 0.6, 'truck': 0.5
                }.get(vehicle_class, 1.0)
                
                can_pass = int(passing_rate * time_step)
                passed = min(count, can_pass)
                
                self.vehicle_counts[lane_id, class_idx] -= passed
                self.waiting_times[lane_id, class_idx] = 0
                vehicles_passed += passed
        
        return vehicles_passed
    
    def calculate_reward(self):
        weighted_queue = 0
        for lane in range(self.num_lanes):
            for class_idx, vehicle_class in enumerate(self.vehicle_classes):
                count = self.vehicle_counts[lane, class_idx]
                weight = self.config.VEHICLE_WEIGHTS.get(vehicle_class, 1.0)
                weighted_queue += count * weight
        
        total_wait = np.sum(self.waiting_times)
        reward = -(weighted_queue * 0.5 + total_wait * 0.1)
        
        return reward


print("✅ Traffic intersection environment created!")


# ============================================================================
# PART 7: DEEP Q-NETWORK (DQN) AGENT
# ============================================================================

class DQN(nn.Module):
    """Deep Q-Network for traffic signal control"""
    
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )
    
    def forward(self, state):
        return self.network(state)


class ReplayMemory:
    """Experience replay buffer"""
    
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)
        self.Experience = namedtuple('Experience', 
                                     ['state', 'action', 'reward', 'next_state', 'done'])
    
    def push(self, state, action, reward, next_state, done):
        self.memory.append(self.Experience(state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    
    def __len__(self):
        return len(self.memory)


class DQNAgent:
    """DQN Agent for adaptive traffic signal control"""
    
    def __init__(self, state_size, action_size, config):
        self.state_size = state_size
        self.action_size = action_size
        self.config = config
        
        self.policy_net = DQN(state_size, action_size).to(device)
        self.target_net = DQN(state_size, action_size).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.LEARNING_RATE)
        self.memory = ReplayMemory(config.MEMORY_SIZE)
        
        self.epsilon = config.EPSILON_START
        self.epsilon_min = config.EPSILON_MIN
        self.epsilon_decay = config.EPSILON_DECAY
        
        self.criterion = nn.MSELoss()
    
    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax().item()
    
    def train(self, batch_size=32):
        if len(self.memory) < batch_size:
            return 0
        
        experiences = self.memory.sample(batch_size)
        
        states = torch.FloatTensor([e.state for e in experiences]).to(device)
        actions = torch.LongTensor([e.action for e in experiences]).unsqueeze(1).to(device)
        rewards = torch.FloatTensor([e.reward for e in experiences]).unsqueeze(1).to(device)
        next_states = torch.FloatTensor([e.next_state for e in experiences]).to(device)
        dones = torch.FloatTensor([e.done for e in experiences]).unsqueeze(1).to(device)
        
        current_q_values = self.policy_net(states).gather(1, actions)
        
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q_values = rewards + (self.config.GAMMA * next_q_values * (1 - dones))
        
        loss = self.criterion(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save_model(self, path):
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
        }, path)
    
    def load_model(self, path):
        checkpoint = torch.load(path, map_location=device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_min)


print("✅ DQN Agent created!")


# ============================================================================
# PART 8: TRAINING AND VISUALIZATION
# ============================================================================

def train_traffic_control_system(num_episodes=1000, max_steps_per_episode=500, 
                                 batch_size=32, target_update_freq=10):
    """Train DRL agent for traffic signal control"""
    
    env = TrafficIntersection(config)
    state_size = config.STATE_SIZE
    action_size = config.ACTION_SIZE
    agent = DQNAgent(state_size, action_size, config)
    
    episode_rewards = []
    episode_losses = []
    avg_waiting_times = []
    
    print("\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70)
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_loss = 0
        
        for step in range(max_steps_per_episode):
            # Simulate vehicle arrivals
            if random.random() < 0.3:
                lane = random.randint(0, config.NUM_LANES - 1)
                vehicle_class = random.choice(config.VEHICLE_CLASSES)
                env.add_vehicles(lane, [{'class': vehicle_class}])
            
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action, time_step=1.0)
            
            agent.memory.push(state, action, reward, next_state, done)
            loss = agent.train(batch_size)
            
            state = next_state
            episode_reward += reward
            episode_loss += loss
        
        agent.decay_epsilon()
        
        if episode % target_update_freq == 0:
            agent.update_target_network()
        
        episode_rewards.append(episode_reward)
        episode_losses.append(episode_loss / max_steps_per_episode)
        avg_waiting_times.append(info['avg_waiting_time'])
        
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_wait = np.mean(avg_waiting_times[-50:])
            print(f"Episode {episode+1}/{num_episodes}")
            print(f"  Avg Reward: {avg_reward:.2f}")
            print(f"  Avg Waiting Time: {avg_wait:.2f}s")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print("-"*70)
    
    print("\n✅ Training completed!")
    
    # Save model
    agent.save_model(config.MODEL_SAVE_PATH / 'dqn_traffic_control.pth')
    
    return agent, {
        'rewards': episode_rewards,
        'losses': episode_losses,
        'waiting_times': avg_waiting_times
    }


def plot_training_results(history):
    """Plot training metrics"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].plot(history['rewards'])
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].set_title('Episode Rewards')
    axes[0].grid(True)
    
    axes[1].plot(history['losses'])
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Training Loss')
    axes[1].grid(True)
    
    axes[2].plot(history['waiting_times'])
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Avg Waiting Time (s)')
    axes[2].set_title('Average Waiting Time')
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig(config.RESULTS_SAVE_PATH / 'training_results.png', dpi=300)
    plt.show()


print("✅ Training and visualization functions created!")


# ============================================================================
# PART 9: MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    
    print("\n" + "="*70)
    print("ADAPTIVE TRAFFIC SIGNAL CONTROL - INTEGRATED VERSION")
    print("="*70)
    
    # Step 1: Load UA-DETRAC Dataset
    print("\n📦 STEP 1: Loading UA-DETRAC Dataset")
    train_dataset, val_dataset = load_uadetrac_dataset(str(config.UADETRAC_ROOT))
    
    if train_dataset is not None:
        # Visualize samples
        print("\n📊 STEP 2: Visualizing Dataset Samples")
        visualize_detections(train_dataset, num_samples=4)
        
        # Analyze statistics
        print("\n📈 STEP 3: Analyzing Dataset Statistics")
        analyze_dataset_statistics(train_dataset)
        
        # Create DataLoaders
        print("\n🔄 STEP 4: Creating DataLoaders")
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
        
        print(f"✅ DataLoaders created!")
        print(f"   Train batches: {len(train_loader)}")
        print(f"   Val batches: {len(val_loader)}")
        
        # Optional: Extract vehicle crops
        # print("\n✂️  STEP 5: Extracting Vehicle Crops (Optional)")
        # extract_vehicle_crops(train_dataset, './vehicle_crops', max_images=1000)
    
    # Step 6: Train DRL Agent (Optional)
    # print("\n🤖 STEP 6: Training DRL Agent")
    # agent, history = train_traffic_control_system(
    #     num_episodes=500,
    #     max_steps_per_episode=200,
    #     batch_size=32
    # )
    # plot_training_results(history)
    
    print("\n" + "="*70)
    print("✅ INTEGRATION COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("1. Uncomment vehicle crop extraction to prepare classification data")
    print("2. Train vehicle classifier on extracted crops")
    print("3. Uncomment DRL training to train the traffic control agent")
    print("4. Evaluate and deploy the system")


if __name__ == "__main__":
    main()
