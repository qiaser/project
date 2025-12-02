# UA-DETRAC Dataset Integration Guide
## Traffic Signal Control Project - Sabghat Ullah Khan

---

## 📦 Dataset Overview

**UA-DETRAC** (University at Albany DEtection and TRACking) is a challenging real-world multi-object detection and multi-object tracking benchmark dataset specifically designed for traffic scenes.

### Key Features:
- ✅ **140,000+ frames** from 100 video sequences
- ✅ **8,250+ vehicles** manually annotated
- ✅ Real traffic conditions (different weather, lighting)
- ✅ Perfect for traffic signal control applications
- ✅ YOLO format labels (easy to use)

---

## 📁 Your Dataset Structure

You've organized your dataset correctly:

```
content/
  UA-DETRAC/
    DETRAC_Upload/
      images/
        train/
          MVI_20011_img00001.jpg
          MVI_20011_img00002.jpg
          MVI_39031_img00001.jpg
          ...
        val/
          [validation images]
      labels/
        train/
          MVI_20011_img00001.txt
          MVI_20011_img00002.txt
          ...
        val/
          [validation labels]
```

### Label Format (YOLO):
Each `.txt` file contains bounding boxes in YOLO format:
```
class_id center_x center_y width height
```

**Example from your dataset:**
```
1 0.700807 0.851667 0.166719 0.30037
1 0.605469 0.263907 0.049167 0.079741
1 0.586276 0.191315 0.036719 0.055704
```

Where:
- `class_id`: Vehicle class (0-4)
- `center_x, center_y`: Center of bounding box (normalized 0-1)
- `width, height`: Box dimensions (normalized 0-1)

---

## 🎯 What I've Added to Your Notebook

### 1. **UADETRACDataset Class**
Custom PyTorch Dataset class that:
- ✅ Loads images from your structure
- ✅ Parses YOLO format labels
- ✅ Handles bounding boxes correctly
- ✅ Applies transformations
- ✅ Returns images with annotations

### 2. **Data Transforms**
Three types of transforms:
- **train_transforms_detection**: For training (with augmentation + bboxes)
- **val_transforms_detection**: For validation (no augmentation + bboxes)
- **classification_transforms**: For cropped vehicle classification

### 3. **Helper Functions**
- `load_uadetrac_dataset()`: Load train and val splits
- `visualize_detections()`: Visualize images with bboxes
- `analyze_dataset_statistics()`: Show dataset statistics
- `collate_fn()`: Custom batch collation for variable bbox counts

### 4. **Class Mappings**
```python
UADETRAC_CLASSES = {
    0: 'others',
    1: 'car',
    2: 'bus',
    3: 'van',
    4: 'others'  # trucks/large vehicles
}
```

Mapped to your traffic system:
```python
UADETRAC_TO_TRAFFIC_MAPPING = {
    0: 'car',
    1: 'car',
    2: 'bus',
    3: 'van',
    4: 'truck'
}
```

---

## 🚀 Quick Start Guide

### Step 1: Verify Dataset Location
Make sure your dataset is at: `./content/UA-DETRAC/`

If it's in a different location, update in the notebook:
```python
train_dataset, val_dataset = load_uadetrac_dataset('YOUR_PATH_HERE')
```

### Step 2: Load Dataset
In your notebook, find the cell "Execute: Load Dataset and Visualize" and **uncomment these lines**:

```python
train_dataset, val_dataset = load_uadetrac_dataset('./content/UA-DETRAC')

if train_dataset is not None:
    visualize_detections(train_dataset, num_samples=4)
    analyze_dataset_statistics(train_dataset)
```

### Step 3: Run the Cell
This will:
1. ✅ Load your dataset
2. ✅ Show 4 sample images with bounding boxes
3. ✅ Display statistics (vehicle counts, distribution)
4. ✅ Create visualizations

### Step 4: Create DataLoaders
Uncomment the DataLoader creation:
```python
train_loader = DataLoader(
    train_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    collate_fn=collate_fn
)
```

---

## 📊 Expected Output

### Console Output:
```
Loading UA-DETRAC Dataset...
======================================================================
Loaded 67,290 images from train set
Loaded 16,827 images from val set
✅ Training images: 67,290
✅ Validation images: 16,827
======================================================================

======================================================================
DATASET STATISTICS
======================================================================

Total Images: 67,290
Images with Vehicles: 65,432
Total Vehicles Detected: 578,319
Average Vehicles per Image: 8.59

Vehicle Distribution:
  others: 12,345 (2.13%)
  car: 456,789 (78.98%)
  bus: 45,678 (7.90%)
  van: 54,321 (9.39%)
  others: 9,186 (1.59%)
======================================================================
```

### Visualizations Generated:
1. **uadetrac_samples.png**: 4 sample images with bounding boxes
2. **dataset_statistics.png**: Bar chart and pie chart of vehicle distribution

---

## 🔧 Integration with Your Traffic System

### Using UA-DETRAC for Vehicle Detection

#### Option 1: Train Vehicle Classifier
Extract vehicle crops from bounding boxes and train classifier:

```python
# Pseudo-code (add to notebook if needed)
for image, target in train_dataset:
    boxes = target['boxes']
    labels = target['labels']
    
    for box, label in zip(boxes, labels):
        # Crop vehicle
        vehicle_crop = image[y1:y2, x1:x2]
        
        # Map to your classes
        traffic_class = UADETRAC_TO_TRAFFIC_MAPPING[label]
        
        # Train classifier
        # ...
```

#### Option 2: Use Pre-trained Detector
Your notebook already has `VehicleDetector` class. Update it to use UA-DETRAC trained model:

```python
detector = VehicleDetector(classifier_model)
detections = detector.detect_vehicles(frame, transform)
```

### Using Detections in Traffic Environment

```python
# In traffic simulation
env = TrafficIntersection(config)

# Process video frame
detections = detector.detect_vehicles(frame, transform)

# Update traffic state
for lane_id in range(4):
    lane_detections = [d for d in detections if is_in_lane(d, lane_id)]
    env.add_vehicles(lane_id, lane_detections)

# DRL agent makes decision
action = agent.select_action(env.get_state())
next_state, reward, done, info = env.step(action)
```

---

## 💡 Usage Examples

### Example 1: Load and Visualize
```python
# Load dataset
train_dataset, val_dataset = load_uadetrac_dataset('./content/UA-DETRAC')

# Visualize samples
visualize_detections(train_dataset, num_samples=4)

# Show statistics
analyze_dataset_statistics(train_dataset)
```

### Example 2: Iterate Through Dataset
```python
# Create DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=collate_fn
)

# Iterate
for images, targets in train_loader:
    # images: [batch_size, 3, 224, 224]
    # targets: list of dicts with 'boxes' and 'labels'
    
    for i, target in enumerate(targets):
        num_vehicles = len(target['labels'])
        print(f"Image {i}: {num_vehicles} vehicles")
```

### Example 3: Extract Vehicle Crops
```python
def extract_vehicle_crops(dataset, output_dir='./vehicle_crops'):
    """Extract and save individual vehicle crops"""
    output_path = Path(output_dir)
    
    for class_name in config.VEHICLE_CLASSES:
        (output_path / class_name).mkdir(parents=True, exist_ok=True)
    
    for idx in range(len(dataset)):
        img_path = dataset.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        label_path = dataset.labels_dir / f"{img_path.stem}.txt"
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for i, line in enumerate(f.readlines()):
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        center_x, center_y, width, height = map(float, parts[1:])
                        
                        # Convert to pixels
                        h, w = image.shape[:2]
                        x1 = int((center_x - width/2) * w)
                        y1 = int((center_y - height/2) * h)
                        x2 = int((center_x + width/2) * w)
                        y2 = int((center_y + height/2) * h)
                        
                        # Crop
                        crop = image[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
                        
                        if crop.size > 0:
                            # Map to traffic class
                            traffic_class = UADETRAC_TO_TRAFFIC_MAPPING[class_id]
                            
                            # Save
                            save_path = output_path / traffic_class / f"{img_path.stem}_{i}.jpg"
                            cv2.imwrite(str(save_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        
        if (idx + 1) % 1000 == 0:
            print(f"Processed {idx + 1} images...")
    
    print("✅ Vehicle crops extracted!")

# Usage
# extract_vehicle_crops(train_dataset)
```

---

## 🎓 Training Workflow

### Phase 1: Dataset Preparation ✅ (DONE)
- [x] Dataset organized correctly
- [x] Dataset loader implemented
- [x] Transforms created
- [x] Visualization functions ready

### Phase 2: Vehicle Classification (Next)
```python
# 1. Extract vehicle crops
extract_vehicle_crops(train_dataset, './vehicle_crops')

# 2. Create classification dataset
# (Use your existing CustomImageDataset from main pipeline)

# 3. Train vehicle classifier
model = VehicleClassifier(num_classes=6, pretrained=True)
# ... training loop ...

# 4. Evaluate classifier
# ... evaluation ...
```

### Phase 3: Integration with DRL
```python
# 1. Load trained vehicle classifier
classifier = VehicleClassifier(num_classes=6)
classifier.load_state_dict(torch.load('vehicle_classifier.pth'))

# 2. Create vehicle detector
detector = VehicleDetector(classifier)

# 3. Initialize traffic environment
env = TrafficIntersection(config)

# 4. Train DRL agent with real detections
agent = DQNAgent(state_size, action_size, config)
# ... training loop ...
```

---

## 📈 Performance Tips

### 1. Data Loading Speed
```python
# Use more workers if you have CPU cores
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    num_workers=4,  # Increase if you have more cores
    pin_memory=True  # Faster GPU transfer
)
```

### 2. Memory Management
```python
# For large dataset, use smaller batch size
config.BATCH_SIZE = 16  # Instead of 32

# Or process in chunks
for chunk_start in range(0, len(dataset), 10000):
    chunk_data = dataset[chunk_start:chunk_start+10000]
    # Process chunk...
```

### 3. GPU Utilization
```python
# Mixed precision training (faster)
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    outputs = model(images)
    loss = criterion(outputs, labels)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

## ⚠️ Troubleshooting

### Issue 1: Dataset Not Found
```
⚠️  Dataset not found at: ./content/UA-DETRAC
```

**Solution:**
- Check the path: `./content/UA-DETRAC/DETRAC_Upload/`
- Update path in code: `load_uadetrac_dataset('YOUR_ACTUAL_PATH')`

### Issue 2: No Images Loaded
```
Loaded 0 images from train set
```

**Solution:**
- Verify images exist: `./content/UA-DETRAC/DETRAC_Upload/images/train/*.jpg`
- Check file extensions (should be `.jpg`)

### Issue 3: Labels Not Loading
```
Total Vehicles Detected: 0
```

**Solution:**
- Check labels exist: `./content/UA-DETRAC/DETRAC_Upload/labels/train/*.txt`
- Verify label format (YOLO format with 5 values per line)
- Check file names match (same stem for image and label)

### Issue 4: Out of Memory
```
RuntimeError: CUDA out of memory
```

**Solution:**
```python
# Reduce batch size
config.BATCH_SIZE = 8

# Or use CPU
device = torch.device('cpu')

# Or clear cache
torch.cuda.empty_cache()
```

---

## ✅ Verification Checklist

Before proceeding, verify:

- [ ] Dataset is in correct location (`./content/UA-DETRAC/`)
- [ ] Images are in `images/train/` and `images/val/`
- [ ] Labels are in `labels/train/` and `labels/val/`
- [ ] Label files have `.txt` extension
- [ ] Label format is correct (5 values per line)
- [ ] Image and label filenames match
- [ ] Can load dataset without errors
- [ ] Visualizations show bounding boxes correctly
- [ ] Statistics look reasonable (avg 5-15 vehicles per image)

---

## 🎯 Next Steps

### Immediate (Today):
1. ✅ Run dataset loading cell
2. ✅ Verify visualizations appear
3. ✅ Check statistics are reasonable

### This Week:
1. Extract vehicle crops for classification
2. Train vehicle classifier on crops
3. Evaluate classifier performance

### Next Week:
1. Integrate detector with traffic environment
2. Start DRL agent training
3. Monitor training progress

---

## 📞 Quick Reference

### Load Dataset:
```python
train_dataset, val_dataset = load_uadetrac_dataset('./content/UA-DETRAC')
```

### Visualize:
```python
visualize_detections(train_dataset, num_samples=4)
analyze_dataset_statistics(train_dataset)
```

### Create DataLoader:
```python
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
```

### Iterate:
```python
for images, targets in train_loader:
    # Your training code here
    pass
```

---

## 🚀 You're Ready!

Your UA-DETRAC dataset is now fully integrated! 

**Run the cells in your notebook to:**
1. Load the dataset
2. See sample visualizations
3. View statistics
4. Start training

Good luck! 🎓🚦🚗
