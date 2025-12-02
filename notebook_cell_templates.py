# ============================================================================
# COPY-PASTE TEMPLATE FOR JUPYTER NOTEBOOK
# ============================================================================
# This file contains code snippets you can directly copy into your
# traffic_signal_drl_project.ipynb notebook cells
# ============================================================================

# ----------------------------------------------------------------------------
# CELL: Execute - Load Dataset and Visualize
# Replace the commented code in your notebook with this active code
# ----------------------------------------------------------------------------

"""
# Load UA-DETRAC dataset
# The dataset should be located at './content/UA-DETRAC'
# If your dataset is in a different location, update the path below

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
else:
    print("⚠️  Dataset not loaded. Please check the dataset path.")
"""

# ----------------------------------------------------------------------------
# NEW CELL: Verify Dataset Structure (Optional)
# Add this as a new cell before loading the dataset
# ----------------------------------------------------------------------------

"""
# Verify that your dataset is properly structured
from uadetrac_utils import verify_dataset_structure

print("Verifying dataset structure...")
results = verify_dataset_structure('./content/UA-DETRAC')

if not results['errors']:
    print("\n✅ Dataset verification passed! Ready to load.")
else:
    print("\n⚠️  Please fix the issues above before proceeding.")
"""

# ----------------------------------------------------------------------------
# NEW CELL: Extract Vehicle Crops (Optional)
# Add this after successfully loading the dataset
# ----------------------------------------------------------------------------

"""
# Extract vehicle crops for classification training
from uadetrac_utils import extract_vehicle_crops

print("Extracting vehicle crops from training dataset...")
print("This may take a while depending on the number of images...")

# Extract from first 10,000 images (adjust as needed)
stats = extract_vehicle_crops(
    train_dataset, 
    output_dir='./vehicle_crops',
    max_images=10000
)

print("\n✅ Vehicle crops saved to ./vehicle_crops/")
print("You can now use these crops to train your vehicle classifier!")
"""

# ----------------------------------------------------------------------------
# NEW CELL: Analyze Vehicle Count Distribution (Optional)
# Add this to understand your dataset better
# ----------------------------------------------------------------------------

"""
# Analyze how many vehicles appear in each image
from uadetrac_utils import count_vehicles_per_image

print("Analyzing vehicle count distribution...")
stats = count_vehicles_per_image(train_dataset)

print("\nThis helps you understand:")
print("- How crowded are the traffic scenes?")
print("- Are there many empty frames?")
print("- What's the typical traffic density?")
"""

# ----------------------------------------------------------------------------
# NEW CELL: Test Dataset Loading (Quick Test)
# Add this to quickly test if dataset loading works
# ----------------------------------------------------------------------------

"""
# Quick test: Load a single sample
print("Testing dataset loading...")

if train_dataset is not None and len(train_dataset) > 0:
    # Get first sample
    image, target = train_dataset[0]
    
    print(f"✅ Successfully loaded sample!")
    print(f"   Image shape: {image.shape}")
    print(f"   Number of vehicles: {len(target['labels'])}")
    print(f"   Vehicle classes: {target['labels']}")
    
    # Display class names
    if len(target['labels']) > 0:
        print(f"\n   Detected vehicles:")
        for i, label in enumerate(target['labels']):
            class_name = UADETRAC_CLASSES.get(int(label), 'unknown')
            traffic_class = UADETRAC_TO_TRAFFIC_MAPPING.get(int(label), 'unknown')
            print(f"      {i+1}. {class_name} → {traffic_class}")
else:
    print("❌ Dataset not loaded or empty")
"""

# ----------------------------------------------------------------------------
# NEW CELL: Iterate Through DataLoader (Test)
# Add this to test the DataLoader
# ----------------------------------------------------------------------------

"""
# Test iterating through the DataLoader
print("Testing DataLoader iteration...")

if 'train_loader' in globals():
    # Get one batch
    images, targets = next(iter(train_loader))
    
    print(f"✅ Successfully loaded batch!")
    print(f"   Batch size: {len(images)}")
    print(f"   Image tensor shape: {images.shape}")
    print(f"   Number of targets: {len(targets)}")
    
    # Show details for first image in batch
    print(f"\n   First image in batch:")
    print(f"      Vehicles detected: {len(targets[0]['labels'])}")
    print(f"      Bounding boxes: {len(targets[0]['boxes'])}")
else:
    print("❌ DataLoader not created yet. Run the dataset loading cell first.")
"""

# ----------------------------------------------------------------------------
# NEW CELL: Update Dataset Path (If Needed)
# Use this if your dataset is in a different location
# ----------------------------------------------------------------------------

"""
# If your dataset is in a different location, update the config
config.UADETRAC_ROOT = Path('YOUR_CUSTOM_PATH_HERE')

# Then reload the dataset
train_dataset, val_dataset = load_uadetrac_dataset(str(config.UADETRAC_ROOT))
"""

# ----------------------------------------------------------------------------
# NEW CELL: Train Vehicle Classifier on Extracted Crops
# Add this after extracting vehicle crops
# ----------------------------------------------------------------------------

"""
# Train vehicle classifier on extracted crops
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

class VehicleCropDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.classes = config.VEHICLE_CLASSES
        self.samples = []
        
        # Load all images
        for class_idx, class_name in enumerate(self.classes):
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.glob('*.jpg'):
                    self.samples.append((str(img_path), class_idx))
        
        print(f"Loaded {len(self.samples)} vehicle crops")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Create dataset from extracted crops
crop_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

crop_dataset = VehicleCropDataset('./vehicle_crops', transform=crop_transform)
crop_loader = DataLoader(crop_dataset, batch_size=32, shuffle=True, num_workers=2)

print(f"✅ Vehicle crop dataset ready for training!")
print(f"   Total crops: {len(crop_dataset)}")
print(f"   Batches: {len(crop_loader)}")

# Now you can train your VehicleClassifier model
# model = VehicleClassifier(num_classes=6, pretrained=True)
# ... training loop ...
"""

# ----------------------------------------------------------------------------
# INSTRUCTIONS
# ----------------------------------------------------------------------------

"""
HOW TO USE THIS TEMPLATE:

1. Open your traffic_signal_drl_project.ipynb notebook

2. Find the cell titled "Execute: Load Dataset and Visualize"
   (around line 569-608 in the notebook)

3. Delete the commented code (lines starting with #)

4. Copy the code from the first template section above

5. Paste it into that cell

6. Run the cell!

OPTIONAL ADDITIONS:

- Add the "Verify Dataset Structure" cell before loading
- Add the "Extract Vehicle Crops" cell after loading
- Add the "Test Dataset Loading" cell to verify everything works
- Add the "Train Vehicle Classifier" cell when ready to train

TROUBLESHOOTING:

If you get errors:
1. Check that the dataset path is correct
2. Verify the dataset structure matches the expected format
3. Make sure all required libraries are installed
4. Check that you have enough memory/disk space

For more help, see UADETRAC_QUICKSTART.md
"""
