# UA-DETRAC Utility Functions
# Additional helper functions for working with the UA-DETRAC dataset

import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm


# Class mappings (must match the main script)
UADETRAC_CLASSES = {
    0: 'others',
    1: 'car',
    2: 'bus',
    3: 'van',
    4: 'others',
}

UADETRAC_TO_TRAFFIC_MAPPING = {
    0: 'car',
    1: 'car',
    2: 'bus',
    3: 'van',
    4: 'truck',
}

# Vehicle classes for traffic system
VEHICLE_CLASSES = ['car', 'bus', 'motorcycle', 'truck', 'rickshaw', 'van']


def extract_vehicle_crops(dataset, output_dir='./vehicle_crops', max_images=None):
    """
    Extract individual vehicle crops from UA-DETRAC dataset for classification training.
    
    Args:
        dataset: UADETRACDataset instance
        output_dir: Directory to save cropped vehicles
        max_images: Maximum number of images to process (None = all)
    
    Returns:
        Dictionary with statistics about extracted crops
    """
    output_path = Path(output_dir)
    
    # Create directories for each class
    for class_name in VEHICLE_CLASSES:
        (output_path / class_name).mkdir(parents=True, exist_ok=True)
    
    stats = {class_name: 0 for class_name in VEHICLE_CLASSES}
    total_images = len(dataset) if max_images is None else min(max_images, len(dataset))
    
    print(f"Extracting vehicle crops from {total_images} images...")
    print("=" * 70)
    
    for idx in tqdm(range(total_images), desc="Extracting vehicles"):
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
                            
                            # Convert YOLO format to pixel coordinates
                            x1 = int((center_x - width/2) * w)
                            y1 = int((center_y - height/2) * h)
                            x2 = int((center_x + width/2) * w)
                            y2 = int((center_y + height/2) * h)
                            
                            # Clamp to image boundaries
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(w, x2), min(h, y2)
                            
                            # Skip if box is too small
                            if (x2 - x1) < 20 or (y2 - y1) < 20:
                                continue
                            
                            # Crop vehicle
                            crop = image[y1:y2, x1:x2]
                            
                            if crop.size > 0:
                                # Map to traffic class
                                traffic_class = UADETRAC_TO_TRAFFIC_MAPPING.get(class_id, 'car')
                                
                                # Save crop
                                save_path = output_path / traffic_class / f"{img_path.stem}_{i}.jpg"
                                cv2.imwrite(str(save_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                                
                                stats[traffic_class] += 1
                        except Exception as e:
                            continue
    
    print("\n" + "=" * 70)
    print("✅ EXTRACTION COMPLETE!")
    print("=" * 70)
    print(f"\nTotal crops extracted by class:")
    for class_name, count in stats.items():
        print(f"  {class_name:15s}: {count:,}")
    print(f"\n  {'TOTAL':15s}: {sum(stats.values()):,}")
    print("=" * 70)
    
    return stats


def verify_dataset_structure(dataset_path='./content/UA-DETRAC'):
    """
    Verify that UA-DETRAC dataset is properly structured and accessible.
    
    Args:
        dataset_path: Root path to UA-DETRAC dataset
    
    Returns:
        Dictionary with verification results
    """
    dataset_path = Path(dataset_path)
    results = {
        'path_exists': False,
        'has_train_images': False,
        'has_val_images': False,
        'has_train_labels': False,
        'has_val_labels': False,
        'train_image_count': 0,
        'val_image_count': 0,
        'train_label_count': 0,
        'val_label_count': 0,
        'sample_label_format': None,
        'errors': []
    }
    
    print("=" * 70)
    print("VERIFYING UA-DETRAC DATASET STRUCTURE")
    print("=" * 70)
    
    # Check root path
    if not dataset_path.exists():
        results['errors'].append(f"Dataset path not found: {dataset_path}")
        print(f"❌ Dataset path not found: {dataset_path}")
        return results
    
    results['path_exists'] = True
    print(f"✅ Dataset path exists: {dataset_path}")
    
    # Check directory structure
    base_path = dataset_path / 'DETRAC_Upload'
    
    # Check images
    train_images_path = base_path / 'images' / 'train'
    val_images_path = base_path / 'images' / 'val'
    train_labels_path = base_path / 'labels' / 'train'
    val_labels_path = base_path / 'labels' / 'val'
    
    if train_images_path.exists():
        results['has_train_images'] = True
        train_images = list(train_images_path.glob('*.jpg'))
        results['train_image_count'] = len(train_images)
        print(f"✅ Train images found: {len(train_images):,}")
    else:
        results['errors'].append(f"Train images path not found: {train_images_path}")
        print(f"❌ Train images path not found")
    
    if val_images_path.exists():
        results['has_val_images'] = True
        val_images = list(val_images_path.glob('*.jpg'))
        results['val_image_count'] = len(val_images)
        print(f"✅ Validation images found: {len(val_images):,}")
    else:
        results['errors'].append(f"Val images path not found: {val_images_path}")
        print(f"❌ Validation images path not found")
    
    # Check labels
    if train_labels_path.exists():
        results['has_train_labels'] = True
        train_labels = list(train_labels_path.glob('*.txt'))
        results['train_label_count'] = len(train_labels)
        print(f"✅ Train labels found: {len(train_labels):,}")
        
        # Check sample label format
        if train_labels:
            with open(train_labels[0], 'r') as f:
                sample = f.readline().strip()
                results['sample_label_format'] = sample
                parts = sample.split()
                if len(parts) == 5:
                    print(f"✅ Label format correct (5 values): {sample}")
                else:
                    results['errors'].append(f"Invalid label format: {sample}")
                    print(f"⚠️  Warning: Label format may be incorrect: {sample}")
    else:
        results['errors'].append(f"Train labels path not found: {train_labels_path}")
        print(f"❌ Train labels path not found")
    
    if val_labels_path.exists():
        results['has_val_labels'] = True
        val_labels = list(val_labels_path.glob('*.txt'))
        results['val_label_count'] = len(val_labels)
        print(f"✅ Validation labels found: {len(val_labels):,}")
    else:
        results['errors'].append(f"Val labels path not found: {val_labels_path}")
        print(f"❌ Validation labels path not found")
    
    # Summary
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    
    if not results['errors']:
        print("✅ All checks passed! Dataset is ready to use.")
    else:
        print(f"⚠️  Found {len(results['errors'])} issue(s):")
        for error in results['errors']:
            print(f"   - {error}")
    
    print("=" * 70)
    
    return results


def count_vehicles_per_image(dataset, num_samples=10):
    """
    Analyze vehicle count distribution across images
    
    Args:
        dataset: UADETRACDataset instance
        num_samples: Number of sample images to display details for
    
    Returns:
        Dictionary with vehicle count statistics
    """
    vehicle_counts = []
    
    print("Analyzing vehicle counts per image...")
    
    for idx in tqdm(range(len(dataset)), desc="Processing images"):
        label_path = dataset.labels_dir / f"{dataset.image_files[idx].stem}.txt"
        
        count = 0
        if label_path.exists():
            with open(label_path, 'r') as f:
                count = len(f.readlines())
        
        vehicle_counts.append(count)
    
    vehicle_counts = np.array(vehicle_counts)
    
    print("\n" + "=" * 70)
    print("VEHICLE COUNT STATISTICS")
    print("=" * 70)
    print(f"Total images: {len(vehicle_counts)}")
    print(f"Images with vehicles: {np.sum(vehicle_counts > 0)}")
    print(f"Images without vehicles: {np.sum(vehicle_counts == 0)}")
    print(f"\nVehicle count statistics:")
    print(f"  Mean: {np.mean(vehicle_counts):.2f}")
    print(f"  Median: {np.median(vehicle_counts):.2f}")
    print(f"  Min: {np.min(vehicle_counts)}")
    print(f"  Max: {np.max(vehicle_counts)}")
    print(f"  Std: {np.std(vehicle_counts):.2f}")
    
    # Show distribution
    print(f"\nDistribution:")
    bins = [0, 1, 5, 10, 20, 50, 100, np.inf]
    labels = ['0', '1-4', '5-9', '10-19', '20-49', '50-99', '100+']
    
    for i in range(len(bins)-1):
        count = np.sum((vehicle_counts >= bins[i]) & (vehicle_counts < bins[i+1]))
        percentage = count / len(vehicle_counts) * 100
        print(f"  {labels[i]:8s}: {count:6d} ({percentage:5.2f}%)")
    
    print("=" * 70)
    
    return {
        'counts': vehicle_counts,
        'mean': np.mean(vehicle_counts),
        'median': np.median(vehicle_counts),
        'min': np.min(vehicle_counts),
        'max': np.max(vehicle_counts),
        'std': np.std(vehicle_counts)
    }


def create_train_val_split(source_dir, train_ratio=0.8, seed=42):
    """
    Create train/val split from a single directory of images and labels
    
    Args:
        source_dir: Directory containing images and labels
        train_ratio: Ratio of training data (default 0.8)
        seed: Random seed for reproducibility
    
    Returns:
        Number of files moved to train and val
    """
    source_path = Path(source_dir)
    images_path = source_path / 'images'
    labels_path = source_path / 'labels'
    
    # Create output directories
    train_images_path = source_path / 'images' / 'train'
    val_images_path = source_path / 'images' / 'val'
    train_labels_path = source_path / 'labels' / 'train'
    val_labels_path = source_path / 'labels' / 'val'
    
    train_images_path.mkdir(parents=True, exist_ok=True)
    val_images_path.mkdir(parents=True, exist_ok=True)
    train_labels_path.mkdir(parents=True, exist_ok=True)
    val_labels_path.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_files = sorted(list(images_path.glob('*.jpg')))
    
    # Shuffle with seed
    np.random.seed(seed)
    indices = np.random.permutation(len(image_files))
    
    split_idx = int(len(image_files) * train_ratio)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    print(f"Splitting {len(image_files)} images...")
    print(f"Train: {len(train_indices)}, Val: {len(val_indices)}")
    
    # Move files
    for idx in tqdm(train_indices, desc="Moving train files"):
        img_file = image_files[idx]
        label_file = labels_path / f"{img_file.stem}.txt"
        
        # Move image
        img_file.rename(train_images_path / img_file.name)
        
        # Move label if exists
        if label_file.exists():
            label_file.rename(train_labels_path / label_file.name)
    
    for idx in tqdm(val_indices, desc="Moving val files"):
        img_file = image_files[idx]
        label_file = labels_path / f"{img_file.stem}.txt"
        
        # Move image
        img_file.rename(val_images_path / img_file.name)
        
        # Move label if exists
        if label_file.exists():
            label_file.rename(val_labels_path / label_file.name)
    
    print("✅ Split complete!")
    
    return len(train_indices), len(val_indices)


if __name__ == "__main__":
    print("UA-DETRAC Utility Functions")
    print("=" * 70)
    print("\nAvailable functions:")
    print("1. extract_vehicle_crops() - Extract vehicle crops for classification")
    print("2. verify_dataset_structure() - Verify dataset structure")
    print("3. count_vehicles_per_image() - Analyze vehicle count distribution")
    print("4. create_train_val_split() - Create train/val split")
    print("\nImport this module to use these functions.")
