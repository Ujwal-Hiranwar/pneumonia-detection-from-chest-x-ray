# Pneumonia Detection from Chest X-rays - Phase 1: Data Preprocessing & Setup

## Project Overview
A mini-project for pneumonia detection using 100 chest X-ray images, combining **YOLOv8** for localization and **DenseNet121** for classification.

**Project Specifications:**
- **Dataset Size:** 100 chest X-ray images
- **Image Size:** 640×640 pixels
- **Models:** YOLOv8 (localization) + DenseNet121 (classification)
- **Image Format:** PNG/JPEG (converted from DICOM if needed)

---

## Project Structure

```
pneumonia-detection/
│
├── data/
│   ├── raw/                          # Store original 100 images here
│   │   ├── normal/                   # ~50 normal X-rays
│   │   └── pneumonia/                # ~50 pneumonia X-rays
│   │
│   ├── processed/
│   │   ├── images/                   # Processed 640×640 images
│   │   │   ├── train/
│   │   │   │   ├── normal/
│   │   │   │   └── pneumonia/
│   │   │   ├── val/
│   │   │   │   ├── normal/
│   │   │   │   └── pneumonia/
│   │   │   └── test/
│   │   │       ├── normal/
│   │   │       └── pneumonia/
│   │   └── labels/                   # YOLO format labels (if available)
│   │       ├── train/
│   │       ├── val/
│   │       └── test/
│   │
│   └── metadata.csv                  # Image metadata and labels
│
├── models/
│   ├── densenet121/                  # DenseNet121 classification model
│   ├── yolov8/                       # YOLOv8 localization model
│   └── pretrained/                   # Pre-trained weights
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_augmentation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── data_augmentation.py
│   ├── lung_segmentation.py
│   └── utils.py
│
├── outputs/
│   ├── visualizations/
│   └── logs/
│
├── requirements.txt
├── config.yaml
└── README.md
```

---

## Data Organization

### Image Storage Guidelines

**Raw Images (100 total):**
- **Location:** `data/raw/`
- **Format:** PNG or JPEG (if DICOM, convert first)
- **Distribution:**
  - `data/raw/normal/` → 50 normal chest X-rays
  - `data/raw/pneumonia/` → 50 pneumonia chest X-rays
- **Naming Convention:** 
  - `normal_001.png` to `normal_050.png`
  - `pneumonia_001.png` to `pneumonia_050.png`

**Processed Images:**
- **Location:** `data/processed/images/`
- **Format:** PNG (640×640)
- **Split Ratio:**
  - Training: 70 images (35 normal + 35 pneumonia)
  - Validation: 15 images (7-8 each class)
  - Testing: 15 images (7-8 each class)

---

## Phase 1: Data Preprocessing & Setup

### Objectives
1. Set up project environment and dependencies
2. Organize and load raw images
3. Convert DICOM to PNG/JPEG (if applicable)
4. Preprocess images (resize, normalize)
5. Perform lung segmentation
6. Create train/val/test splits
7. Generate metadata file

---

## Phase 1 Implementation

### Step 1: Environment Setup

#### 1.1 Install Dependencies

Create `requirements.txt`:

```txt
# Core Dependencies
numpy==1.24.3
pandas==2.0.3
matplotlib==3.7.2
seaborn==0.12.2
Pillow==10.0.0
opencv-python==4.8.0.76
scikit-learn==1.3.0
scikit-image==0.21.0

# Deep Learning
torch==2.0.1
torchvision==0.15.2
ultralytics==8.0.200
timm==0.9.7

# Medical Imaging
pydicom==2.4.3
SimpleITK==2.2.1

# Data Augmentation
albumentations==1.3.1

# Visualization
plotly==5.16.1
tqdm==4.66.1

# Utilities
pyyaml==6.0.1
```

**Installation Command:**
```bash
pip install -r requirements.txt
```

---

### Step 2: Configuration File

Create `config.yaml`:

```yaml
# Project Configuration

project:
  name: "Pneumonia Detection"
  version: "1.0.0"
  seed: 42

paths:
  raw_data: "data/raw"
  processed_data: "data/processed"
  models: "models"
  outputs: "outputs"

data:
  total_images: 100
  image_size: 640
  train_split: 0.70
  val_split: 0.15
  test_split: 0.15
  classes:
    - "normal"
    - "pneumonia"

preprocessing:
  image_format: "png"
  target_size: [640, 640]
  normalize_mean: [0.485, 0.456, 0.406]
  normalize_std: [0.229, 0.224, 0.225]
  
augmentation:
  enabled: true
  rotation_range: 15
  flip_horizontal: true
  brightness_range: [0.8, 1.2]
  zoom_range: [0.9, 1.1]

lung_segmentation:
  enabled: true
  method: "unet"  # Options: unet, threshold, none
  
models:
  densenet121:
    input_size: 640
    num_classes: 2
    pretrained: true
  yolov8:
    model_size: "n"  # nano for small dataset
    input_size: 640
```

---

### Step 3: Data Loading Module

Create `src/__init__.py`:

```python
# Empty file to make src a package
```

Create `src/data_preprocessing.py`:

```python
import os
import shutil
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import pydicom
from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml
from tqdm import tqdm

class DataPreprocessor:
    def __init__(self, config_path='config.yaml'):
        """Initialize data preprocessor with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.raw_path = Path(self.config['paths']['raw_data'])
        self.processed_path = Path(self.config['paths']['processed_data'])
        self.image_size = tuple(self.config['preprocessing']['target_size'])
        
    def load_dicom_image(self, dicom_path):
        """
        Load and convert DICOM image to numpy array
        
        Args:
            dicom_path: Path to DICOM file
            
        Returns:
            numpy array of image
        """
        dicom = pydicom.dcmread(dicom_path)
        image = dicom.pixel_array
        
        # Normalize to 0-255 range
        image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
        
        # Convert to RGB if grayscale
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
        return image
    
    def convert_dicom_to_png(self, input_dir, output_dir):
        """
        Convert all DICOM files to PNG
        
        Args:
            input_dir: Directory containing DICOM files
            output_dir: Directory to save PNG files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        dicom_files = list(Path(input_dir).glob('*.dcm'))
        
        for dicom_file in tqdm(dicom_files, desc="Converting DICOM to PNG"):
            try:
                image = self.load_dicom_image(dicom_file)
                
                # Save as PNG
                output_path = Path(output_dir) / f"{dicom_file.stem}.png"
                Image.fromarray(image).save(output_path)
                
            except Exception as e:
                print(f"Error converting {dicom_file}: {e}")
    
    def resize_and_normalize(self, image_path, target_size=(640, 640)):
        """
        Resize image to target size and normalize
        
        Args:
            image_path: Path to image
            target_size: Target dimensions (width, height)
            
        Returns:
            Processed image as numpy array
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Resize
        image = image.resize(target_size, Image.LANCZOS)
        
        # Convert to numpy array
        image_array = np.array(image)
        
        return image_array
    
    def normalize_image(self, image):
        """
        Normalize image using ImageNet statistics
        
        Args:
            image: numpy array (H, W, C)
            
        Returns:
            Normalized image
        """
        mean = np.array(self.config['preprocessing']['normalize_mean'])
        std = np.array(self.config['preprocessing']['normalize_std'])
        
        # Convert to float and normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Apply mean and std
        image = (image - mean) / std
        
        return image
    
    def create_metadata(self):
        """
        Create metadata CSV file with image paths and labels
        
        Returns:
            DataFrame with metadata
        """
        data = []
        
        for class_name in self.config['data']['classes']:
            class_path = self.raw_path / class_name
            
            if not class_path.exists():
                print(f"Warning: {class_path} does not exist")
                continue
            
            images = list(class_path.glob('*.png')) + list(class_path.glob('*.jpg')) + list(class_path.glob('*.jpeg'))
            
            for img_path in images:
                data.append({
                    'filename': img_path.name,
                    'filepath': str(img_path),
                    'class': class_name,
                    'label': 1 if class_name == 'pneumonia' else 0
                })
        
        df = pd.DataFrame(data)
        
        # Save metadata
        metadata_path = self.raw_path.parent / 'metadata.csv'
        df.to_csv(metadata_path, index=False)
        
        print(f"\nMetadata created: {metadata_path}")
        print(f"Total images: {len(df)}")
        print(f"Class distribution:\n{df['class'].value_counts()}")
        
        return df
    
    def train_val_test_split(self, df):
        """
        Split data into train/val/test sets
        
        Args:
            df: Metadata DataFrame
            
        Returns:
            train_df, val_df, test_df
        """
        train_ratio = self.config['data']['train_split']
        val_ratio = self.config['data']['val_split']
        test_ratio = self.config['data']['test_split']
        
        # Stratified split
        train_df, temp_df = train_test_split(
            df, 
            test_size=(1 - train_ratio),
            stratify=df['label'],
            random_state=self.config['project']['seed']
        )
        
        val_size = val_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - val_size),
            stratify=temp_df['label'],
            random_state=self.config['project']['seed']
        )
        
        print(f"\nData split:")
        print(f"Train: {len(train_df)} images")
        print(f"Val: {len(val_df)} images")
        print(f"Test: {len(test_df)} images")
        
        return train_df, val_df, test_df
    
    def process_and_save_images(self, df, split_name):
        """
        Process images and save to processed directory
        
        Args:
            df: DataFrame with image paths
            split_name: 'train', 'val', or 'test'
        """
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {split_name} images"):
            try:
                # Read and resize image
                image = self.resize_and_normalize(row['filepath'], self.image_size)
                
                # Create output directory
                output_dir = self.processed_path / 'images' / split_name / row['class']
                output_dir.mkdir(parents=True, exist_ok=True)
                
                # Save processed image
                output_path = output_dir / row['filename']
                Image.fromarray(image).save(output_path)
                
            except Exception as e:
                print(f"Error processing {row['filename']}: {e}")
    
    def run_preprocessing(self):
        """
        Run complete preprocessing pipeline
        """
        print("=" * 60)
        print("PNEUMONIA DETECTION - PHASE 1: DATA PREPROCESSING")
        print("=" * 60)
        
        # Step 1: Create metadata
        print("\n[1/4] Creating metadata...")
        df = self.create_metadata()
        
        # Step 2: Split data
        print("\n[2/4] Splitting data...")
        train_df, val_df, test_df = self.train_val_test_split(df)
        
        # Step 3: Process and save images
        print("\n[3/4] Processing images...")
        self.process_and_save_images(train_df, 'train')
        self.process_and_save_images(val_df, 'val')
        self.process_and_save_images(test_df, 'test')
        
        # Step 4: Save split information
        print("\n[4/4] Saving split information...")
        train_df.to_csv(self.processed_path / 'train_metadata.csv', index=False)
        val_df.to_csv(self.processed_path / 'val_metadata.csv', index=False)
        test_df.to_csv(self.processed_path / 'test_metadata.csv', index=False)
        
        print("\n" + "=" * 60)
        print("PREPROCESSING COMPLETE!")
        print("=" * 60)
        print(f"\nProcessed images saved to: {self.processed_path}")
```

---

### Step 4: Data Augmentation Module

Create `src/data_augmentation.py`:

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from pathlib import Path
import yaml

class DataAugmentor:
    def __init__(self, config_path='config.yaml'):
        """Initialize data augmentor with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.aug_config = self.config['augmentation']
        self.image_size = self.config['preprocessing']['target_size'][0]
        
    def get_train_transforms(self):
        """
        Get augmentation pipeline for training
        
        Returns:
            Albumentations compose object
        """
        transforms = []
        
        if self.aug_config['enabled']:
            transforms.extend([
                # Spatial transforms
                A.Rotate(
                    limit=self.aug_config['rotation_range'], 
                    p=0.5
                ),
                
                # Flip
                A.HorizontalFlip(p=0.5) if self.aug_config['flip_horizontal'] else A.NoOp(),
                
                # Zoom/Scale
                A.ShiftScaleRotate(
                    shift_limit=0.0625,
                    scale_limit=0.1,
                    rotate_limit=0,
                    p=0.5
                ),
                
                # Brightness/Contrast
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                
                # Add artificial opacity (simulating pneumonia patterns)
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                
                # Elastic transform for medical images
                A.ElasticTransform(
                    alpha=1,
                    sigma=50,
                    alpha_affine=50,
                    p=0.3
                ),
            ])
        
        # Always apply normalization
        transforms.extend([
            A.Normalize(
                mean=self.config['preprocessing']['normalize_mean'],
                std=self.config['preprocessing']['normalize_std']
            ),
            ToTensorV2()
        ])
        
        return A.Compose(transforms)
    
    def get_val_transforms(self):
        """
        Get transforms for validation (no augmentation)
        
        Returns:
            Albumentations compose object
        """
        return A.Compose([
            A.Normalize(
                mean=self.config['preprocessing']['normalize_mean'],
                std=self.config['preprocessing']['normalize_std']
            ),
            ToTensorV2()
        ])
    
    def get_test_transforms(self):
        """
        Get transforms for testing (no augmentation)
        
        Returns:
            Albumentations compose object
        """
        return self.get_val_transforms()
    
    def visualize_augmentations(self, image_path, num_samples=5):
        """
        Visualize augmentation effects
        
        Args:
            image_path: Path to sample image
            num_samples: Number of augmented samples to generate
        """
        import matplotlib.pyplot as plt
        
        # Load image
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get transforms
        transform = self.get_train_transforms()
        
        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        # Augmented images
        for i in range(1, num_samples + 1):
            augmented = transform(image=image)['image']
            
            # Convert tensor back to image for visualization
            aug_img = augmented.permute(1, 2, 0).numpy()
            aug_img = aug_img * np.array(self.config['preprocessing']['normalize_std']) + \
                      np.array(self.config['preprocessing']['normalize_mean'])
            aug_img = np.clip(aug_img, 0, 1)
            
            axes[i].imshow(aug_img)
            axes[i].set_title(f'Augmented {i}')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('outputs/visualizations/augmentation_examples.png', dpi=150, bbox_inches='tight')
        print("Augmentation visualization saved to: outputs/visualizations/augmentation_examples.png")
```

---

### Step 5: Lung Segmentation Module

Create `src/lung_segmentation.py`:

```python
import cv2
import numpy as np
from PIL import Image
import torch
from pathlib import Path
import yaml

class LungSegmentor:
    def __init__(self, config_path='config.yaml'):
        """Initialize lung segmentor"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.method = self.config['lung_segmentation']['method']
        self.enabled = self.config['lung_segmentation']['enabled']
    
    def threshold_based_segmentation(self, image):
        """
        Simple threshold-based lung segmentation
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            Segmented image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Threshold using Otsu's method
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create mask
        mask = np.zeros_like(gray)
        
        # Keep only large contours (lungs)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:  # Minimum area threshold
                cv2.drawContours(mask, [contour], -1, 255, -1)
        
        # Apply mask to original image
        if len(image.shape) == 3:
            mask_3d = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
            segmented = cv2.bitwise_and(image, mask_3d)
        else:
            segmented = cv2.bitwise_and(image, mask)
        
        return segmented
    
    def unet_segmentation(self, image):
        """
        U-Net based lung segmentation (placeholder for Phase 2)
        
        Args:
            image: Input image
            
        Returns:
            Segmented image
        """
        # Placeholder - will be implemented in Phase 2
        print("U-Net segmentation will be implemented in Phase 2")
        return self.threshold_based_segmentation(image)
    
    def segment_image(self, image):
        """
        Segment lungs from chest X-ray
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            Segmented image
        """
        if not self.enabled:
            return image
        
        if self.method == 'threshold':
            return self.threshold_based_segmentation(image)
        elif self.method == 'unet':
            return self.unet_segmentation(image)
        else:
            return image
    
    def segment_dataset(self, input_dir, output_dir):
        """
        Segment all images in a directory
        
        Args:
            input_dir: Directory containing images
            output_dir: Directory to save segmented images
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        image_files = list(input_path.glob('*.png')) + list(input_path.glob('*.jpg'))
        
        for img_file in image_files:
            # Load image
            image = cv2.imread(str(img_file))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Segment
            segmented = self.segment_image(image)
            
            # Save
            output_file = output_path / img_file.name
            Image.fromarray(segmented).save(output_file)
        
        print(f"Segmentation complete. Saved to: {output_path}")
```

---

### Step 6: Utility Functions

Create `src/utils.py`:

```python
import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import yaml

def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def create_directory_structure(base_path='./'):
    """Create project directory structure"""
    directories = [
        'data/raw/normal',
        'data/raw/pneumonia',
        'data/processed/images/train/normal',
        'data/processed/images/train/pneumonia',
        'data/processed/images/val/normal',
        'data/processed/images/val/pneumonia',
        'data/processed/images/test/normal',
        'data/processed/images/test/pneumonia',
        'data/processed/labels/train',
        'data/processed/labels/val',
        'data/processed/labels/test',
        'models/densenet121',
        'models/yolov8',
        'models/pretrained',
        'notebooks',
        'src',
        'outputs/visualizations',
        'outputs/logs'
    ]
    
    for directory in directories:
        path = Path(base_path) / directory
        path.mkdir(parents=True, exist_ok=True)
    
    print("Directory structure created successfully!")

def visualize_class_distribution(metadata_df, save_path='outputs/visualizations/class_distribution.png'):
    """Visualize class distribution"""
    plt.figure(figsize=(10, 6))
    
    class_counts = metadata_df['class'].value_counts()
    
    plt.subplot(1, 2, 1)
    class_counts.plot(kind='bar', color=['skyblue', 'salmon'])
    plt.title('Class Distribution')
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    
    plt.subplot(1, 2, 2)
    plt.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%',
            colors=['skyblue', 'salmon'], startangle=90)
    plt.title('Class Distribution (%)')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Class distribution visualization saved to: {save_path}")

def visualize_sample_images(metadata_df, num_samples=8, save_path='outputs/visualizations/sample_images.png'):
    """Visualize sample images from dataset"""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    
    # Sample images from each class
    normal_samples = metadata_df[metadata_df['class'] == 'normal'].sample(num_samples // 2)
    pneumonia_samples = metadata_df[metadata_df['class'] == 'pneumonia'].sample(num_samples // 2)
    
    samples = pd.concat([normal_samples, pneumonia_samples])
    
    for idx, (_, row) in enumerate(samples.iterrows()):
        img = plt.imread(row['filepath'])
        axes[idx].imshow(img, cmap='gray')
        axes[idx].set_title(f"{row['class'].upper()}", fontsize=12, fontweight='bold')
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Sample images visualization saved to: {save_path}")

def check_image_properties(metadata_df):
    """Check image properties (size, format, etc.)"""
    print("\n" + "=" * 60)
    print("IMAGE PROPERTIES CHECK")
    print("=" * 60)
    
    sizes = []
    formats = []
    
    for _, row in metadata_df.iterrows():
        img = Image.open(row['filepath'])
        sizes.append(img.size)
        formats.append(img.format)
    
    unique_sizes = set(sizes)
    unique_formats = set(formats)
    
    print(f"\nUnique image sizes: {unique_sizes}")
    print(f"Unique image formats: {unique_formats}")
    print(f"\nSize distribution:")
    
    from collections import Counter
    size_counts = Counter(sizes)
    for size, count in size_counts.items():
        print(f"  {size}: {count} images")
```

---

### Step 7: Main Preprocessing Script

Create `main_preprocessing.py`:

```python
"""
Main script to run Phase 1: Data Preprocessing
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.data_preprocessing import DataPreprocessor
from src.data_augmentation import DataAugmentor
from src.lung_segmentation import LungSegmentor
from src.utils import set_seed, create_directory_structure, visualize_class_distribution

def main():
    """Run Phase 1 preprocessing pipeline"""
    
    # Set random seed
    set_seed(42)
    
    # Create directory structure
    print("Creating directory structure...")
    create_directory_structure()
    
    print("\n" + "=" * 70)
    print(" " * 15 + "PNEUMONIA DETECTION - PHASE 1")
    print(" " * 10 + "Data Preprocessing & Setup")
    print("=" * 70)
    
    # Check if raw data exists
    raw_data_path = Path('data/raw')
    if not (raw_data_path / 'normal').exists() or not (raw_data_path / 'pneumonia').exists():
        print("\n⚠️  WARNING: Raw data not found!")
        print("\nPlease place your images in the following directories:")
        print("  - data/raw/normal/     (50 normal chest X-rays)")
        print("  - data/raw/pneumonia/  (50 pneumonia chest X-rays)")
        print("\nImage format: PNG or JPEG")
        print("Naming convention: normal_001.png, pneumonia_001.png, etc.")
        return
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(config_path='config.yaml')
    
    # Run preprocessing
    preprocessor.run_preprocessing()
    
    # Visualize data distribution
    print("\nGenerating visualizations...")
    import pandas as pd
    metadata_df = pd.read_csv('data/metadata.csv')
    visualize_class_distribution(metadata_df)
    
    print("\n" + "=" * 70)
    print(" " * 20 + "PHASE 1 COMPLETE!")
    print("=" * 70)
    print("\n✅ Preprocessing completed successfully!")
    print("\nNext steps:")
    print("  1. Check processed images in: data/processed/images/")
    print("  2. Review visualizations in: outputs/visualizations/")
    print("  3. Proceed to Phase 2: Model Training")

if __name__ == "__main__":
    main()
```

---

### Step 8: Jupyter Notebook for Data Exploration

Create `notebooks/01_data_exploration.ipynb`:

```python
# Cell 1: Import libraries
import sys
sys.path.append('../')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import cv2
from PIL import Image

from src.utils import set_seed, visualize_class_distribution, visualize_sample_images, check_image_properties

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
set_seed(42)

# Cell 2: Load metadata
metadata_df = pd.read_csv('../data/metadata.csv')
print("Dataset Information:")
print(f"Total images: {len(metadata_df)}")
print(f"\nClass distribution:")
print(metadata_df['class'].value_counts())
print(f"\nFirst few rows:")
metadata_df.head()

# Cell 3: Visualize class distribution
visualize_class_distribution(metadata_df)

# Cell 4: Check image properties
check_image_properties(metadata_df)

# Cell 5: Visualize sample images
visualize_sample_images(metadata_df)

# Cell 6: Analyze image statistics
def analyze_image_statistics(df):
    """Analyze pixel intensity statistics"""
    stats = []
    
    for _, row in df.iterrows():
        img = np.array(Image.open(row['filepath']).convert('L'))
        stats.append({
            'class': row['class'],
            'mean': img.mean(),
            'std': img.std(),
            'min': img.min(),
            'max': img.max()
        })
    
    stats_df = pd.DataFrame(stats)
    return stats_df

stats_df = analyze_image_statistics(metadata_df)

# Plot statistics
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0, 0].hist(stats_df[stats_df['class']=='normal']['mean'], alpha=0.5, label='Normal', bins=20)
axes[0, 0].hist(stats_df[stats_df['class']=='pneumonia']['mean'], alpha=0.5, label='Pneumonia', bins=20)
axes[0, 0].set_title('Mean Pixel Intensity Distribution')
axes[0, 0].legend()

axes[0, 1].hist(stats_df[stats_df['class']=='normal']['std'], alpha=0.5, label='Normal', bins=20)
axes[0, 1].hist(stats_df[stats_df['class']=='pneumonia']['std'], alpha=0.5, label='Pneumonia', bins=20)
axes[0, 1].set_title('Standard Deviation Distribution')
axes[0, 1].legend()

axes[1, 0].boxplot([stats_df[stats_df['class']=='normal']['mean'], 
                     stats_df[stats_df['class']=='pneumonia']['mean']],
                    labels=['Normal', 'Pneumonia'])
axes[1, 0].set_title('Mean Intensity by Class')

axes[1, 1].boxplot([stats_df[stats_df['class']=='normal']['std'], 
                     stats_df[stats_df['class']=='pneumonia']['std']],
                    labels=['Normal', 'Pneumonia'])
axes[1, 1].set_title('Std Deviation by Class')

plt.tight_layout()
plt.savefig('../outputs/visualizations/image_statistics.png', dpi=150)
print("Statistics visualization saved!")
```

---

## Phase 1 Execution Steps

### Step-by-Step Execution

1. **Setup Project Structure**
   ```bash
   # Create project directory
   mkdir pneumonia-detection
   cd pneumonia-detection
   
   # Create directory structure
   python -c "from src.utils import create_directory_structure; create_directory_structure()"
   ```

2. **Place Raw Images**
   - Place 50 normal X-ray images in `data/raw/normal/`
   - Place 50 pneumonia X-ray images in `data/raw/pneumonia/`
   - Use naming convention: `normal_001.png`, `pneumonia_001.png`, etc.

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run Preprocessing**
   ```bash
   python main_preprocessing.py
   ```

5. **Explore Data (Optional)**
   ```bash
   jupyter notebook notebooks/01_data_exploration.ipynb
   ```

---

## Expected Outputs

After completing Phase 1, you should have:

1. **Processed Images:**
   - `data/processed/images/train/` (70 images)
   - `data/processed/images/val/` (15 images)
   - `data/processed/images/test/` (15 images)

2. **Metadata Files:**
   - `data/metadata.csv` (all 100 images)
   - `data/processed/train_metadata.csv`
   - `data/processed/val_metadata.csv`
   - `data/processed/test_metadata.csv`

3. **Visualizations:**
   - `outputs/visualizations/class_distribution.png`
   - `outputs/visualizations/sample_images.png`
   - `outputs/visualizations/augmentation_examples.png`

---

## Validation Checklist

- [ ] All 100 images are in `data/raw/` (50 normal + 50 pneumonia)
- [ ] Images are in PNG/JPEG format
- [ ] Directory structure is created
- [ ] Dependencies are installed
- [ ] Preprocessing script runs without errors
- [ ] Train/Val/Test splits are created (70/15/15)
- [ ] Metadata CSV files are generated
- [ ] Visualizations are saved in `outputs/visualizations/`
- [ ] All images are resized to 640×640
- [ ] Class distribution is balanced

---

## Troubleshooting

### Common Issues and Solutions

1. **Import Error:**
   ```bash
   # Make sure you're in the project root directory
   # Add src to Python path
   export PYTHONPATH="${PYTHONPATH}:$(pwd)"
   ```

2. **Missing Raw Data:**
   - Ensure images are placed in correct directories
   - Check file extensions (.png, .jpg, .jpeg)
   - Verify folder names match configuration

3. **Memory Issues:**
   - Process images in batches
   - Reduce image size if needed
   - Close unnecessary applications

4. **DICOM Conversion Issues:**
   - Ensure pydicom is installed
   - Check DICOM file integrity
   - Use SimpleITK as alternative

---

## Next Steps

After completing Phase 1, you will proceed to:

**Phase 2: Model Training**
- Build DenseNet121 classification model
- Implement YOLOv8 for localization
- Train models with processed data
- Implement transfer learning

**Phase 3: Model Evaluation & Deployment**
- Evaluate model performance
- Create ensemble predictions
- Build web application
- Deploy model

---

## Additional Notes

### Image Requirements
- **Format:** PNG or JPEG (preferred: PNG for lossless compression)
- **Size:** Original size (will be resized to 640×640 during preprocessing)
- **Quality:** High resolution chest X-rays
- **Orientation:** Standard PA (Posteroanterior) view preferred

### Data Sources
You can obtain chest X-ray images from:
- RSNA Pneumonia Detection Challenge
- NIH Chest X-ray Dataset
- Kaggle Chest X-ray datasets
- Hospital datasets (with proper permissions)

### Hardware Requirements
- **Minimum:** 8GB RAM, Intel i5 or equivalent
- **Recommended:** 16GB RAM, NVIDIA GPU (for training in Phase 2)
- **Storage:** At least 2GB free space

---

## Phase 1 Summary

✅ **Completed Tasks:**
1. Project structure setup
2. Configuration management
3. Data loading and preprocessing
4. Image resizing to 640×640
5. Train/Val/Test splitting (70/15/15)
6. Data augmentation pipeline
7. Lung segmentation module
8. Utility functions
9. Metadata generation
10. Visualization tools

🎯 **Ready for Phase 2:**
- All images preprocessed and organized
- Data splits created
- Augmentation pipeline ready
- Baseline statistics computed

---

## Phase 2 Implementation

### Step 1: Custom Dataset Classes

Create `src/dataset.py`:

```python
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from pathlib import Path
import yaml

class ChestXrayDataset(Dataset):
    """
    Custom Dataset for Chest X-ray Classification
    """
    def __init__(self, metadata_csv, transform=None, config_path='config.yaml'):
        """
        Args:
            metadata_csv: Path to metadata CSV file
            transform: Albumentations transforms
            config_path: Path to config file
        """
        self.df = pd.read_csv(metadata_csv)
        self.transform = transform
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        image_path = row['filepath']
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get label
        label = row['label']
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        else:
            # Default normalization
            image = image.astype(np.float32) / 255.0
            image = torch.from_numpy(image).permute(2, 0, 1)
        
        return {
            'image': image,
            'label': torch.tensor(label, dtype=torch.long),
            'filename': row['filename']
        }


class ChestXrayYOLODataset(Dataset):
    """
    Custom Dataset for YOLO Localization
    Expects YOLO format labels: class_id x_center y_center width height (normalized)
    """
    def __init__(self, image_dir, label_dir, transform=None, img_size=640):
        """
        Args:
            image_dir: Directory containing images
            label_dir: Directory containing YOLO format labels
            transform: Albumentations transforms
            img_size: Image size
        """
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.transform = transform
        self.img_size = img_size
        
        self.image_files = list(self.image_dir.glob('*/*.png')) + \
                          list(self.image_dir.glob('*/*.jpg'))
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load corresponding label
        label_path = self.label_dir / img_path.stem.replace('.png', '.txt').replace('.jpg', '.txt')
        
        boxes = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    class_id, x_center, y_center, width, height = map(float, line.strip().split())
                    boxes.append([class_id, x_center, y_center, width, height])
        
        boxes = np.array(boxes) if boxes else np.zeros((0, 5))
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image, bboxes=boxes)
            image = augmented['image']
            boxes = augmented['bboxes']
        
        return {
            'image': image,
            'boxes': torch.tensor(boxes, dtype=torch.float32),
            'filename': img_path.name
        }


def get_dataloaders(config_path='config.yaml', batch_size=8, num_workers=4):
    """
    Create train, validation, and test dataloaders
    
    Args:
        config_path: Path to config file
        batch_size: Batch size
        num_workers: Number of workers for data loading
        
    Returns:
        train_loader, val_loader, test_loader
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Define transforms
    train_transform = A.Compose([
        A.Rotate(limit=15, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=0, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.Normalize(
            mean=config['preprocessing']['normalize_mean'],
            std=config['preprocessing']['normalize_std']
        ),
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Normalize(
            mean=config['preprocessing']['normalize_mean'],
            std=config['preprocessing']['normalize_std']
        ),
        ToTensorV2()
    ])
    
    # Create datasets
    train_dataset = ChestXrayDataset(
        metadata_csv='data/processed/train_metadata.csv',
        transform=train_transform,
        config_path=config_path
    )
    
    val_dataset = ChestXrayDataset(
        metadata_csv='data/processed/val_metadata.csv',
        transform=val_transform,
        config_path=config_path
    )
    
    test_dataset = ChestXrayDataset(
        metadata_csv='data/processed/test_metadata.csv',
        transform=val_transform,
        config_path=config_path
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
```

---

### Step 2: Attention Mechanisms

Create `src/attention_modules.py`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block
    """
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        batch, channels, _, _ = x.size()
        
        # Squeeze
        y = self.squeeze(x).view(batch, channels)
        
        # Excitation
        y = self.excitation(y).view(batch, channels, 1, 1)
        
        # Scale
        return x * y.expand_as(x)


class ChannelAttention(nn.Module):
    """
    Channel Attention Module (part of CBAM)
    """
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module (part of CBAM)
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out)


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module
    """
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        # Channel attention
        x = x * self.channel_attention(x)
        # Spatial attention
        x = x * self.spatial_attention(x)
        return x
```

---

### Step 3: DenseNet121 Classification Model

Create `src/models_classification.py`:

```python
import torch
import torch.nn as nn
import torchvision.models as models
from src.attention_modules import SEBlock, CBAM

class DenseNet121Classifier(nn.Module):
    """
    DenseNet121 with Attention for Pneumonia Classification
    """
    def __init__(self, num_classes=2, pretrained=True, attention_type='se'):
        """
        Args:
            num_classes: Number of output classes
            pretrained: Use ImageNet pretrained weights
            attention_type: 'se', 'cbam', or None
        """
        super(DenseNet121Classifier, self).__init__()
        
        # Load pretrained DenseNet121
        self.densenet = models.densenet121(pretrained=pretrained)
        
        # Get number of features
        num_features = self.densenet.classifier.in_features
        
        # Remove original classifier
        self.densenet.classifier = nn.Identity()
        
        # Add attention mechanism
        self.attention_type = attention_type
        if attention_type == 'se':
            self.attention = SEBlock(num_features)
        elif attention_type == 'cbam':
            self.attention = CBAM(num_features)
        else:
            self.attention = None
        
        # Custom classifier with dropout
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        # Extract features
        features = self.densenet.features(x)
        
        # Apply attention
        if self.attention is not None:
            features = self.attention(features)
        
        # Global average pooling
        out = nn.functional.adaptive_avg_pool2d(features, (1, 1))
        out = torch.flatten(out, 1)
        
        # Classification
        out = self.classifier(out)
        
        return out
    
    def extract_features(self, x):
        """Extract features for visualization"""
        features = self.densenet.features(x)
        if self.attention is not None:
            features = self.attention(features)
        return features


class ResNet50Classifier(nn.Module):
    """
    ResNet50 with Attention for Pneumonia Classification (Alternative)
    """
    def __init__(self, num_classes=2, pretrained=True, attention_type='se'):
        super(ResNet50Classifier, self).__init__()
        
        # Load pretrained ResNet50
        self.resnet = models.resnet50(pretrained=pretrained)
        
        # Get number of features
        num_features = self.resnet.fc.in_features
        
        # Remove original fc layer
        self.resnet.fc = nn.Identity()
        
        # Add attention
        self.attention_type = attention_type
        if attention_type == 'se':
            self.attention = SEBlock(num_features)
        elif attention_type == 'cbam':
            self.attention = CBAM(num_features)
        else:
            self.attention = None
        
        # Custom classifier
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        # Extract features
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)
        
        # Apply attention
        if self.attention is not None:
            x = self.attention(x)
        
        # Global average pooling
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        
        # Classification
        x = self.classifier(x)
        
        return x
```

---

### Step 4: Custom Loss Functions

Create `src/losses.py`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: Weighting factor for class balance
            gamma: Focusing parameter
            reduction: 'mean' or 'sum'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predictions (batch_size, num_classes)
            targets: Ground truth labels (batch_size)
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted Cross Entropy Loss for class imbalance
    """
    def __init__(self, weights=None):
        """
        Args:
            weights: Class weights (tensor)
        """
        super(WeightedCrossEntropyLoss, self).__init__()
        self.weights = weights
    
    def forward(self, inputs, targets):
        return F.cross_entropy(inputs, targets, weight=self.weights)


class IoULoss(nn.Module):
    """
    IoU Loss for bounding box regression
    """
    def __init__(self, reduction='mean'):
        super(IoULoss, self).__init__()
        self.reduction = reduction
    
    def forward(self, pred_boxes, target_boxes):
        """
        Args:
            pred_boxes: Predicted boxes (N, 4) - [x1, y1, x2, y2]
            target_boxes: Target boxes (N, 4) - [x1, y1, x2, y2]
        """
        # Calculate intersection
        x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
        y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
        x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
        y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])
        
        intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
        
        # Calculate union
        pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
        target_area = (target_boxes[:, 2] - target_boxes[:, 0]) * (target_boxes[:, 3] - target_boxes[:, 1])
        union = pred_area + target_area - intersection
        
        # Calculate IoU
        iou = intersection / (union + 1e-6)
        
        # IoU loss
        loss = 1 - iou
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class GIoULoss(nn.Module):
    """
    Generalized IoU Loss for better bounding box regression
    """
    def __init__(self, reduction='mean'):
        super(GIoULoss, self).__init__()
        self.reduction = reduction
    
    def forward(self, pred_boxes, target_boxes):
        """
        Args:
            pred_boxes: Predicted boxes (N, 4) - [x1, y1, x2, y2]
            target_boxes: Target boxes (N, 4) - [x1, y1, x2, y2]
        """
        # Calculate IoU
        x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
        y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
        x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
        y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])
        
        intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
        
        pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
        target_area = (target_boxes[:, 2] - target_boxes[:, 0]) * (target_boxes[:, 3] - target_boxes[:, 1])
        union = pred_area + target_area - intersection
        
        iou = intersection / (union + 1e-6)
        
        # Calculate smallest enclosing box
        c_x1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
        c_y1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
        c_x2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
        c_y2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])
        
        c_area = (c_x2 - c_x1) * (c_y2 - c_y1)
        
        # GIoU
        giou = iou - (c_area - union) / (c_area + 1e-6)
        
        # GIoU loss
        loss = 1 - giou
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CombinedLoss(nn.Module):
    """
    Combined loss for multi-task learning (classification + localization)
    """
    def __init__(self, classification_weight=1.0, localization_weight=1.0):
        super(CombinedLoss, self).__init__()
        self.classification_weight = classification_weight
        self.localization_weight = localization_weight
        
        self.classification_loss = FocalLoss()
        self.localization_loss = GIoULoss()
    
    def forward(self, cls_pred, cls_target, box_pred=None, box_target=None):
        """
        Args:
            cls_pred: Classification predictions
            cls_target: Classification targets
            box_pred: Bounding box predictions (optional)
            box_target: Bounding box targets (optional)
        """
        # Classification loss
        cls_loss = self.classification_loss(cls_pred, cls_target)
        
        # Localization loss (if boxes provided)
        if box_pred is not None and box_target is not None:
            loc_loss = self.localization_loss(box_pred, box_target)
            total_loss = self.classification_weight * cls_loss + \
                        self.localization_weight * loc_loss
            return total_loss, cls_loss, loc_loss
        
        return cls_loss
```

---

### Step 5: Training Module

Create `src/trainer.py`:

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
import numpy as np
from tqdm import tqdm
import time
from pathlib import Path
import yaml

class ModelTrainer:
    """
    Trainer class for pneumonia classification model
    """
    def __init__(self, model, train_loader, val_loader, config_path='config.yaml'):
        """
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            config_path: Path to config file
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Loss function
        self.criterion = self._get_loss_function()
        
        # Optimizer
        self.optimizer = self._get_optimizer()
        
        # Learning rate scheduler
        self.scheduler = self._get_scheduler()
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_model_path = None
    
    def _get_loss_function(self):
        """Get loss function based on config"""
        from src.losses import FocalLoss, WeightedCrossEntropyLoss
        
        loss_type = self.config.get('training', {}).get('loss', 'focal')
        
        if loss_type == 'focal':
            return FocalLoss(alpha=0.25, gamma=2.0)
        elif loss_type == 'weighted_ce':
            # Calculate class weights
            weights = torch.tensor([1.0, 1.0])  # Adjust based on class distribution
            return WeightedCrossEntropyLoss(weights=weights.to(self.device))
        else:
            return nn.CrossEntropyLoss()
    
    def _get_optimizer(self):
        """Get optimizer based on config"""
        optimizer_type = self.config.get('training', {}).get('optimizer', 'adamw')
        lr = self.config.get('training', {}).get('learning_rate', 1e-4)
        weight_decay = self.config.get('training', {}).get('weight_decay', 1e-4)
        
        if optimizer_type == 'adamw':
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'sgd':
            return optim.SGD(self.model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
        else:
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
    
    def _get_scheduler(self):
        """Get learning rate scheduler"""
        scheduler_type = self.config.get('training', {}).get('scheduler', 'cosine')
        epochs = self.config.get('training', {}).get('epochs', 50)
        
        if scheduler_type == 'cosine':
            return CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
        elif scheduler_type == 'plateau':
            return ReduceLROnPlateau(self.optimizer, mode='max', factor=0.5, patience=5)
        elif scheduler_type == 'step':
            return StepLR(self.optimizer, step_size=10, gamma=0.1)
        else:
            return None
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': running_loss / total,
                'acc': 100. * correct / total
            })
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Statistics
                running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, epochs=50, save_dir='models/densenet121'):
        """
        Full training loop
        
        Args:
            epochs: Number of training epochs
            save_dir: Directory to save models
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\nTraining on device: {self.device}")
        print(f"Total epochs: {epochs}\n")
        
        for epoch in range(epochs):
            print(f"Epoch {epoch+1}/{epochs}")
            print("-" * 60)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # Print statistics
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"Learning Rate: {current_lr:.6f}\n")
            
            # Update learning rate scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_path = save_path / f'best_model_epoch_{epoch+1}.pth'
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'history': self.history
                }, self.best_model_path)
                print(f"✓ Best model saved: {self.best_model_path}\n")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                checkpoint_path = save_path / f'checkpoint_epoch_{epoch+1}.pth'
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                    'history': self.history
                }, checkpoint_path)
        
        print("=" * 60)
        print(f"Training completed!")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        print(f"Best model saved at: {self.best_model_path}")
        print("=" * 60)
        
        return self.history
    
    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        
        print(f"Checkpoint loaded from: {checkpoint_path}")
        
        return checkpoint.get('epoch', 0)
```

---

### Step 6: YOLOv8 Localization Training

Create `src/yolo_trainer.py`:

```python
from ultralytics import YOLO
import yaml
from pathlib import Path
import torch

class YOLOv8Trainer:
    """
    Trainer for YOLOv8 pneumonia localization
    """
    def __init__(self, config_path='config.yaml'):
        """
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize YOLOv8 model
        model_size = self.config['models']['yolov8']['model_size']
        self.model = YOLO(f'yolov8{model_size}.pt')  # n, s, m, l, x
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    def prepare_yolo_data_yaml(self, output_path='data/yolo_data.yaml'):
        """
        Prepare YOLO data configuration file
        
        Args:
            output_path: Path to save YOLO data config
        """
        data_config = {
            'path': str(Path('data/processed').absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'names': {
                0: 'normal',
                1: 'pneumonia'
            },
            'nc': 2  # number of classes
        }
        
        with open(output_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        print(f"YOLO data config saved to: {output_path}")
        return output_path
    
    def train(self, epochs=100, img_size=640, batch_size=8, data_yaml='data/yolo_data.yaml'):
        """
        Train YOLOv8 model
        
        Args:
            epochs: Number of training epochs
            img_size: Input image size
            batch_size: Batch size
            data_yaml: Path to YOLO data configuration
        """
        print("\n" + "=" * 60)
        print("YOLOv8 TRAINING - PNEUMONIA LOCALIZATION")
        print("=" * 60 + "\n")
        
        # Train model
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            device=self.device,
            project='models/yolov8',
            name='pneumonia_detection',
            exist_ok=True,
            pretrained=True,
            optimizer='AdamW',
            lr0=0.001,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            box=7.5,
            cls=0.5,
            dfl=1.5,
            plots=True,
            save=True,
            save_period=10,
            cache=False,
            workers=4,
            verbose=True
        )
        
        print("\n" + "=" * 60)
        print("YOLOv8 TRAINING COMPLETED!")
        print("=" * 60)
        
        return results
    
    def validate(self, data_yaml='data/yolo_data.yaml'):
        """Validate YOLOv8 model"""
        results = self.model.val(
            data=data_yaml,
            device=self.device,
            plots=True
        )
        return results
    
    def predict(self, source, save=True, conf=0.25):
        """
        Make predictions with YOLOv8
        
        Args:
            source: Image path or directory
            save: Save results
            conf: Confidence threshold
        """
        results = self.model.predict(
            source=source,
            save=save,
            conf=conf,
            device=self.device,
            project='outputs/predictions',
            name='yolov8'
        )
        return results
    
    def export(self, format='onnx'):
        """Export model to different formats"""
        self.model.export(format=format)
```

---

### Step 7: Metrics and Evaluation

Create `src/metrics.py`:

```python
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class MetricsCalculator:
    """
    Calculate and visualize classification metrics
    """
    def __init__(self, num_classes=2, class_names=None):
        """
        Args:
            num_classes: Number of classes
            class_names: List of class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f'Class {i}' for i in range(num_classes)]
        
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.all_preds = []
        self.all_labels = []
        self.all_probs = []
    
    def update(self, preds, labels, probs=None):
        """
        Update metrics with new batch
        
        Args:
            preds: Predicted labels
            labels: True labels
            probs: Prediction probabilities (optional)
        """
        self.all_preds.extend(preds.cpu().numpy() if torch.is_tensor(preds) else preds)
        self.all_labels.extend(labels.cpu().numpy() if torch.is_tensor(labels) else labels)
        
        if probs is not None:
            self.all_probs.extend(probs.cpu().numpy() if torch.is_tensor(probs) else probs)
    
    def compute(self):
        """Compute all metrics"""
        preds = np.array(self.all_preds)
        labels = np.array(self.all_labels)
        
        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'precision': precision_score(labels, preds, average='weighted', zero_division=0),
            'recall': recall_score(labels, preds, average='weighted', zero_division=0),
            'f1': f1_score(labels, preds, average='weighted', zero_division=0),
        }
        
        # ROC-AUC (if probabilities available)
        if len(self.all_probs) > 0:
            probs = np.array(self.all_probs)
            if self.num_classes == 2:
                metrics['roc_auc'] = roc_auc_score(labels, probs[:, 1])
            else:
                metrics['roc_auc'] = roc_auc_score(labels, probs, multi_class='ovr')
        
        # Per-class metrics
        metrics['per_class_precision'] = precision_score(labels, preds, average=None, zero_division=0)
        metrics['per_class_recall'] = recall_score(labels, preds, average=None, zero_division=0)
        metrics['per_class_f1'] = f1_score(labels, preds, average=None, zero_division=0)
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(labels, preds)
        
        return metrics
    
    def print_metrics(self, metrics):
        """Print metrics in formatted way"""
        print("\n" + "=" * 60)
        print("EVALUATION METRICS")
        print("=" * 60)
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1']:.4f}")
        
        if 'roc_auc' in metrics:
            print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        print("\nPer-Class Metrics:")
        print("-" * 60)
        for i, class_name in enumerate(self.class_names):
            print(f"{class_name}:")
            print(f"  Precision: {metrics['per_class_precision'][i]:.4f}")
            print(f"  Recall:    {metrics['per_class_recall'][i]:.4f}")
            print(f"  F1-Score:  {metrics['per_class_f1'][i]:.4f}")
        
        print("\nClassification Report:")
        print("-" * 60)
        print(classification_report(
            self.all_labels, 
            self.all_preds, 
            target_names=self.class_names
        ))
    
    def plot_confusion_matrix(self, save_path='outputs/visualizations/confusion_matrix.png'):
        """Plot confusion matrix"""
        metrics = self.compute()
        cm = metrics['confusion_matrix']
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
        plt.close()
    
    def plot_roc_curve(self, save_path='outputs/visualizations/roc_curve.png'):
        """Plot ROC curve"""
        if len(self.all_probs) == 0:
            print("No probabilities available for ROC curve")
            return
        
        from sklearn.metrics import roc_curve, auc
        
        labels = np.array(self.all_labels)
        probs = np.array(self.all_probs)
        
        plt.figure(figsize=(10, 8))
        
        if self.num_classes == 2:
            fpr, tpr, _ = roc_curve(labels, probs[:, 1])
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.2f})')
        else:
            for i in range(self.num_classes):
                fpr, tpr, _ = roc_curve(labels == i, probs[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, 
                        label=f'{self.class_names[i]} (AUC = {roc_auc:.2f})')
        
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ROC curve saved to: {save_path}")
        plt.close()


def calculate_map(pred_boxes, true_boxes, iou_threshold=0.5):
    """
    Calculate mAP for object detection
    
    Args:
        pred_boxes: List of predicted boxes per image
        true_boxes: List of true boxes per image
        iou_threshold: IoU threshold for matching
    
    Returns:
        mAP score
    """
    from torchvision.ops import box_iou
    
    aps = []
    
    for pred, true in zip(pred_boxes, true_boxes):
        if len(true) == 0:
            continue
        
        if len(pred) == 0:
            aps.append(0.0)
            continue
        
        # Calculate IoU matrix
        ious = box_iou(
            torch.tensor(pred[:, :4]), 
            torch.tensor(true[:, :4])
        )
        
        # Match predictions to ground truth
        max_ious, matches = ious.max(dim=1)
        
        # Calculate precision and recall
        tp = (max_ious >= iou_threshold).sum().item()
        fp = (max_ious < iou_threshold).sum().item()
        fn = len(true) - tp
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # Average precision
        ap = precision * recall if recall > 0 else 0
        aps.append(ap)
    
    mAP = np.mean(aps) if aps else 0.0
    return mAP
```

---

### Step 8: Update Configuration

Update `config.yaml` with training parameters:

```yaml
# Add to existing config.yaml

training:
  # Classification training
  epochs: 50
  batch_size: 8
  learning_rate: 0.0001
  weight_decay: 0.0001
  optimizer: 'adamw'  # adamw, sgd, adam
  scheduler: 'cosine'  # cosine, plateau, step
  loss: 'focal'  # focal, weighted_ce, cross_entropy
  
  # Early stopping
  early_stopping:
    enabled: true
    patience: 10
    min_delta: 0.001
  
  # Model checkpointing
  save_best: true
  save_frequency: 10
  
  # YOLO training
  yolo:
    epochs: 100
    img_size: 640
    batch_size: 8
    confidence_threshold: 0.25
    iou_threshold: 0.45

attention:
  type: 'se'  # se, cbam, none
  reduction: 16

multi_scale:
  enabled: true
  scales: [512, 640, 768]
```

---

### Step 9: Main Training Script

Create `main_training.py`:

```python
"""
Main script to run Phase 2: Model Training
"""

import sys
from pathlib import Path
import torch
import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.dataset import get_dataloaders
from src.models_classification import DenseNet121Classifier
from src.trainer import ModelTrainer
from src.yolo_trainer import YOLOv8Trainer
from src.utils import set_seed

def train_classification_model(config_path='config.yaml'):
    """Train DenseNet121 classification model"""
    
    print("\n" + "=" * 70)
    print(" " * 15 + "PHASE 2: CLASSIFICATION TRAINING")
    print(" " * 20 + "DenseNet121 + Attention")
    print("=" * 70 + "\n")
    
    # Set seed
    set_seed(42)
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Get dataloaders
    print("Loading datasets...")
    train_loader, val_loader, test_loader = get_dataloaders(
        config_path=config_path,
        batch_size=config['training']['batch_size'],
        num_workers=4
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}\n")
    
    # Create model
    print("Creating model...")
    model = DenseNet121Classifier(
        num_classes=config['models']['densenet121']['num_classes'],
        pretrained=config['models']['densenet121']['pretrained'],
        attention_type=config['attention']['type']
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")
    
    # Create trainer
    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config_path=config_path
    )
    
    # Train model
    history = trainer.train(
        epochs=config['training']['epochs'],
        save_dir='models/densenet121'
    )
    
    return trainer, history


def train_yolo_model(config_path='config.yaml'):
    """Train YOLOv8 localization model"""
    
    print("\n" + "=" * 70)
    print(" " * 15 + "PHASE 2: LOCALIZATION TRAINING")
    print(" " * 25 + "YOLOv8")
    print("=" * 70 + "\n")
    
    # Set seed
    set_seed(42)
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create YOLO trainer
    yolo_trainer = YOLOv8Trainer(config_path=config_path)
    
    # Prepare YOLO data config
    data_yaml = yolo_trainer.prepare_yolo_data_yaml()
    
    # Train YOLO model
    results = yolo_trainer.train(
        epochs=config['training']['yolo']['epochs'],
        img_size=config['training']['yolo']['img_size'],
        batch_size=config['training']['yolo']['batch_size'],
        data_yaml=data_yaml
    )
    
    return yolo_trainer, results


def main():
    """Main training pipeline"""
    
    print("\n" + "=" * 70)
    print(" " * 10 + "PNEUMONIA DETECTION - PHASE 2: MODEL TRAINING")
    print("=" * 70)
    
    # Check if preprocessing is complete
    processed_path = Path('data/processed')
    if not processed_path.exists():
        print("\n⚠️  ERROR: Processed data not found!")
        print("Please run Phase 1 preprocessing first:")
        print("  python main_preprocessing.py\n")
        return
    
    # User choice
    print("\nSelect training mode:")
    print("  1. Train Classification Model (DenseNet121)")
    print("  2. Train Localization Model (YOLOv8)")
    print("  3. Train Both Models")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == '1':
        # Train classification only
        trainer, history = train_classification_model()
        
        # Plot training history
        plot_training_history(history)
        
    elif choice == '2':
        # Train YOLO only
        yolo_trainer, results = train_yolo_model()
        
    elif choice == '3':
        # Train both models
        print("\n" + "=" * 70)
        print("TRAINING BOTH MODELS")
        print("=" * 70)
        
        # First train classification
        trainer, history = train_classification_model()
        plot_training_history(history)
        
        # Then train localization
        yolo_trainer, results = train_yolo_model()
        
    else:
        print("Invalid choice!")
        return
    
    print("\n" + "=" * 70)
    print(" " * 20 + "PHASE 2 COMPLETE!")
    print("=" * 70)
    print("\n✅ Training completed successfully!")
    print("\nNext steps:")
    print("  1. Check trained models in: models/")
    print("  2. Review training visualizations in: outputs/visualizations/")
    print("  3. Proceed to Phase 3: Model Evaluation & Deployment")


def plot_training_history(history):
    """Plot training history"""
    import matplotlib.pyplot as plt
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], label='Train Loss', marker='o')
    axes[0, 0].plot(epochs, history['val_loss'], label='Val Loss', marker='s')
    axes[0, 0].set_title('Loss vs Epochs', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, history['train_acc'], label='Train Acc', marker='o')
    axes[0, 1].plot(epochs, history['val_acc'], label='Val Acc', marker='s')
    axes[0, 1].set_title('Accuracy vs Epochs', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Learning rate
    axes[1, 0].plot(epochs, history['lr'], marker='o', color='green')
    axes[1, 0].set_title('Learning Rate vs Epochs', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(alpha=0.3)
    
    # Summary
    axes[1, 1].axis('off')
    summary_text = f"""
    Training Summary
    
    Best Val Accuracy: {max(history['val_acc']):.2f}%
    Final Train Loss: {history['train_loss'][-1]:.4f}
    Final Val Loss: {history['val_loss'][-1]:.4f}
    Total Epochs: {len(epochs)}
    """
    axes[1, 1].text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('outputs/visualizations/training_history.png', dpi=150, bbox_inches='tight')
    print("Training history plot saved to: outputs/visualizations/training_history.png")
    plt.close()


if __name__ == "__main__":
    main()
```

---

### Step 10: Training Notebook

Create `notebooks/02_model_training.ipynb`:

```python
# Cell 1: Imports
import sys
sys.path.append('../')

import torch
import yaml
import matplotlib.pyplot as plt
import seaborn as sns

from src.dataset import get_dataloaders
from src.models_classification import DenseNet121Classifier
from src.trainer import ModelTrainer
from src.utils import set_seed

set_seed(42)

# Cell 2: Load configuration
with open('../config.yaml', 'r') as f:
    config = yaml.safe_load(f)

print("Configuration loaded:")
print(f"Batch size: {config['training']['batch_size']}")
print(f"Learning rate: {config['training']['learning_rate']}")
print(f"Epochs: {config['training']['epochs']}")
print(f"Optimizer: {config['training']['optimizer']}")

# Cell 3: Get dataloaders
train_loader, val_loader, test_loader = get_dataloaders(
    config_path='../config.yaml',
    batch_size=config['training']['batch_size']
)

print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")
print(f"Test batches: {len(test_loader)}")

# Cell 4: Visualize batch
batch = next(iter(train_loader))
images = batch['image']
labels = batch['label']

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.ravel()

for idx in range(8):
    img = images[idx].permute(1, 2, 0).numpy()
    # Denormalize
    img = img * config['preprocessing']['normalize_std'] + config['preprocessing']['normalize_mean']
    img = np.clip(img, 0, 1)
    
    axes[idx].imshow(img)
    axes[idx].set_title(f"Label: {'Pneumonia' if labels[idx]==1 else 'Normal'}")
    axes[idx].axis('off')

plt.tight_layout()
plt.show()

# Cell 5: Create model
model = DenseNet121Classifier(
    num_classes=2,
    pretrained=True,
    attention_type='se'
)

print("Model created successfully!")
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

# Cell 6: Create trainer
trainer = ModelTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config_path='../config.yaml'
)

# Cell 7: Train model (small test)
history = trainer.train(epochs=5, save_dir='../models/densenet121_test')

# Cell 8: Plot results
epochs = range(1, len(history['train_loss']) + 1)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs, history['train_loss'], label='Train')
plt.plot(epochs, history['val_loss'], label='Val')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(epochs, history['train_acc'], label='Train')
plt.plot(epochs, history['val_acc'], label='Val')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
```

---

## Phase 2 Execution Steps

### Step-by-Step Execution

1. **Verify Phase 1 Completion**
   ```bash
   # Check if processed data exists
   ls data/processed/images/train/
   ls data/processed/images/val/
   ls data/processed/images/test/
   ```

2. **Update Configuration**
   ```bash
   # Edit config.yaml with training parameters
   nano config.yaml
   ```

3. **Train Classification Model**
   ```bash
   # Run main training script
   python main_training.py
   
   # Select option 1 for classification only
   ```

4. **Train Localization Model (Optional)**
   ```bash
   # Select option 2 for YOLO training
   # Note: YOLO training requires bounding box annotations
   ```

5. **Monitor Training**
   ```bash
   # Training logs will be displayed in console
   # Checkpoints saved in models/densenet121/
   # Visualizations saved in outputs/visualizations/
   ```

6. **Use Jupyter Notebook (Optional)**
   ```bash
   jupyter notebook notebooks/02_model_training.ipynb
   ```

---

## Expected Outputs

After completing Phase 2, you should have:

1. **Trained Models:**
   - `models/densenet121/best_model_epoch_*.pth`
   - `models/densenet121/checkpoint_epoch_*.pth`
   - `models/yolov8/pneumonia_detection/weights/best.pt` (if YOLO trained)

2. **Training Visualizations:**
   - `outputs/visualizations/training_history.png`
   - `outputs/visualizations/loss_curves.png`
   - `outputs/visualizations/accuracy_curves.png`

3. **Training Logs:**
   - Console output with epoch-wise metrics
   - Model performance statistics

---

## Validation Checklist

- [ ] Phase 1 preprocessing completed
- [ ] All dependencies installed
- [ ] Configuration file updated
- [ ] Training script runs without errors
- [ ] Model checkpoints are being saved
- [ ] Training history is being tracked
- [ ] Validation accuracy is improving
- [ ] Best model is automatically saved
- [ ] GPU is being utilized (if available)
- [ ] Training visualizations are generated

---
1. **CUDA Out of Memory:**
   ```python
   # Reduce batch size in config.yaml
   training:
     batch_size: 4  # Instead of 8
   
   # Or clear cache
   torch.cuda.empty_cache()
   ```

2. **Slow Training:**
   ```bash
   # Reduce number of workers
   # In dataset.py, set num_workers=0 or 2
   
   # Enable mixed precision training (add to trainer.py)
   from torch.cuda.amp import autocast, GradScaler
   scaler = GradScaler()
   ```

3. **Model Not Learning:**
   - Check learning rate (try 1e-3 to 1e-5)
   - Verify data augmentation isn't too aggressive
   - Check class balance
   - Ensure labels are correct

4. **Import Errors:**
   ```bash
   # Make sure you're in project root
   export PYTHONPATH="${PYTHONPATH}:$(pwd)"
   ```

---
## Phase 3 Overview

**Objectives:**
1. Evaluate trained classification model (DenseNet121)
2. Evaluate trained localization model (YOLOv8)
3. Implement ensemble learning (combining both models)
4. Generate Grad-CAM visualizations for explainability
5. Implement Test-Time Augmentation (TTA)
6. Apply post-processing (NMS, threshold optimization)
7. Deploy model as web application
8. Generate final predictions in competition format

---

## Data Format and Requirements

### Input Data Structure

Your data should be organized as follows (from Phase 1 & 2):

```
pneumonia-detection/
├── data/
│   ├── raw/
│   │   ├── normal/              # 50 PNG images (640×640)
│   │   └── pneumonia/           # 50 PNG images (640×640)
│   │
│   ├── processed/
│   │   ├── images/
│   │   │   ├── train/           # 70 images (35 normal + 35 pneumonia)
│   │   │   ├── val/             # 15 images
│   │   │   └── test/            # 15 images (for Phase 3 evaluation)
│   │   └── labels/              # YOLO format bounding boxes
│   │       ├── train/
│   │       ├── val/
│   │       └── test/
│   │
│   ├── metadata.csv             # All 100 images metadata
│   ├── train_metadata.csv       # Train split metadata
│   ├── val_metadata.csv         # Validation split metadata
│   └── test_metadata.csv        # Test split metadata (used in Phase 3)
│
├── models/
│   ├── densenet121/
│   │   └── best_model_epoch_*.pth    # Trained classification model
│   └── yolov8/
│       └── pneumonia_detection/
│           └── weights/best.pt        # Trained YOLO model
```

### Data Specifications

**Image Format:**
- **Size:** 640×640 pixels
- **Format:** PNG (RGB, 3 channels)
- **Normalization:** ImageNet statistics
  - Mean: [0.485, 0.456, 0.406]
  - Std: [0.229, 0.224, 0.225]

**Labels Format:**

1. **Classification Labels (CSV):**
```csv
patientId,filename,filepath,class,label
abc123,abc123.png,data/processed/images/test/normal/abc123.png,normal,0
xyz789,xyz789.png,data/processed/images/test/pneumonia/xyz789.png,pneumonia,1
```

2. **YOLO Labels (TXT):**
```
# Format: class_id x_center y_center width height (all normalized 0-1)
1 0.512 0.478 0.234 0.198
1 0.723 0.623 0.156 0.142
```

**Bounding Box Format:**
- **YOLO Format:** Normalized center coordinates (x_center, y_center, width, height)
- **RSNA Competition Format:** Absolute coordinates (x_min, y_min, width, height)
- **Conversion Required:** Phase 3 includes conversion utilities

### Expected Outputs

**Prediction Format (RSNA Competition):**
```csv
patientId,PredictionString
patient1,
patient2,0.95 100 200 150 100
patient3,0.87 50 60 120 130 0.92 300 250 100 110
```

**Explanation:**
- Empty `PredictionString` = No pneumonia detected
- Non-empty = `confidence x y width height` for each bounding box
- Multiple boxes separated by spaces

---

## Phase 3 Implementation

### Step 1: Model Evaluation Module

Create `src/evaluator.py`:

```python
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import yaml
import matplotlib.pyplot as plt
import seaborn as sns

from src.metrics import MetricsCalculator
from src.models_classification import DenseNet121Classifier

class ModelEvaluator:
    """
    Comprehensive model evaluation for classification and localization
    """
    def __init__(self, model, test_loader, device='cuda', config_path='config.yaml'):
        """
        Args:
            model: Trained PyTorch model
            test_loader: Test data loader
            device: Device to run evaluation on
            config_path: Path to config file
        """
        self.model = model
        self.test_loader = test_loader
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.metrics_calculator = MetricsCalculator(
            num_classes=2,
            class_names=['Normal', 'Pneumonia']
        )
    
    def evaluate(self, save_results=True):
        """
        Evaluate model on test set
        
        Returns:
            Dictionary containing evaluation metrics
        """
        print("\n" + "=" * 60)
        print("MODEL EVALUATION ON TEST SET")
        print("=" * 60)
        
        all_predictions = []
        all_labels = []
        all_probs = []
        all_filenames = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc='Evaluating'):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                filenames = batch['filename']
                
                # Forward pass
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                # Store results
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_filenames.extend(filenames)
        
        # Update metrics calculator
        self.metrics_calculator.update(
            preds=all_predictions,
            labels=all_labels,
            probs=all_probs
        )
        
        # Compute metrics
        metrics = self.metrics_calculator.compute()
        
        # Print metrics
        self.metrics_calculator.print_metrics(metrics)
        
        # Generate visualizations
        self.metrics_calculator.plot_confusion_matrix()
        self.metrics_calculator.plot_roc_curve()
        
        # Save results
        if save_results:
            results_df = pd.DataFrame({
                'filename': all_filenames,
                'true_label': all_labels,
                'predicted_label': all_predictions,
                'confidence_normal': [p[0] for p in all_probs],
                'confidence_pneumonia': [p[1] for p in all_probs]
            })
            results_df.to_csv('outputs/test_predictions.csv', index=False)
            print(f"\n✅ Results saved to: outputs/test_predictions.csv")
        
        return metrics
    
    def evaluate_with_tta(self, n_augmentations=5):
        """
        Evaluate with Test-Time Augmentation
        
        Args:
            n_augmentations: Number of augmented versions per image
        """
        print("\n" + "=" * 60)
        print("EVALUATION WITH TEST-TIME AUGMENTATION")
        print("=" * 60)
        
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        
        # Define TTA transforms
        tta_transforms = [
            A.Compose([
                A.HorizontalFlip(p=1.0),
                A.Normalize(mean=self.config['preprocessing']['normalize_mean'],
                          std=self.config['preprocessing']['normalize_std']),
                ToTensorV2()
            ]),
            A.Compose([
                A.Rotate(limit=10, p=1.0),
                A.Normalize(mean=self.config['preprocessing']['normalize_mean'],
                          std=self.config['preprocessing']['normalize_std']),
                ToTensorV2()
            ]),
            A.Compose([
                A.RandomBrightnessContrast(p=1.0),
                A.Normalize(mean=self.config['preprocessing']['normalize_mean'],
                          std=self.config['preprocessing']['normalize_std']),
                ToTensorV2()
            ]),
        ]
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc='TTA Evaluation'):
                images = batch['image']
                labels = batch['label'].to(self.device)
                
                # Original predictions
                orig_images = images.to(self.device)
                orig_outputs = self.model(orig_images)
                
                # TTA predictions
                tta_outputs = [orig_outputs]
                
                for transform in tta_transforms[:n_augmentations-1]:
                    aug_images = []
                    for img in images:
                        # Convert to numpy for augmentation
                        img_np = img.permute(1, 2, 0).numpy()
                        img_np = (img_np * np.array(self.config['preprocessing']['normalize_std']) + 
                                 np.array(self.config['preprocessing']['normalize_mean']))
                        img_np = (img_np * 255).astype(np.uint8)
                        
                        # Apply transform
                        augmented = transform(image=img_np)
                        aug_images.append(augmented['image'])
                    
                    aug_batch = torch.stack(aug_images).to(self.device)
                    aug_outputs = self.model(aug_batch)
                    tta_outputs.append(aug_outputs)
                
                # Average predictions
                avg_outputs = torch.mean(torch.stack(tta_outputs), dim=0)
                _, predicted = avg_outputs.max(1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate accuracy
        accuracy = (np.array(all_predictions) == np.array(all_labels)).mean() * 100
        print(f"\n✅ TTA Accuracy: {accuracy:.2f}%")
        
        return accuracy
    
    def load_model(self, checkpoint_path):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"✅ Model loaded from: {checkpoint_path}")
```

---

### Step 2: Grad-CAM Visualization

Create `src/gradcam.py`:

```python
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for model explainability
    """
    def __init__(self, model, target_layer):
        """
        Args:
            model: Trained model
            target_layer: Layer to compute gradients from
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image, target_class=None):
        """
        Generate CAM for given input
        
        Args:
            input_image: Input tensor (1, C, H, W)
            target_class: Target class index (if None, use predicted class)
            
        Returns:
            CAM heatmap
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Generate CAM
        gradients = self.gradients[0]
        activations = self.activations[0]
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2), keepdim=True)
        
        # Weighted combination of activation maps
        cam = (weights * activations).sum(dim=0)
        
        # ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()
    
    def visualize(self, input_image, original_image, target_class=None, 
                  save_path=None, alpha=0.4):
        """
        Visualize Grad-CAM overlay
        
        Args:
            input_image: Preprocessed input tensor
            original_image: Original image (numpy array)
            target_class: Target class for CAM
            save_path: Path to save visualization
            alpha: Overlay transparency
        """
        # Generate CAM
        cam = self.generate_cam(input_image, target_class)
        
        # Resize CAM to original image size
        h, w = original_image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Convert CAM to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Normalize original image
        if original_image.max() <= 1.0:
            original_image = (original_image * 255).astype(np.uint8)
        
        # Overlay heatmap on original image
        overlay = cv2.addWeighted(original_image, 1-alpha, heatmap, alpha, 0)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(cam_resized, cmap='jet')
        axes[1].set_title('Grad-CAM')
        axes[1].axis('off')
        
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Grad-CAM saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        return overlay


def generate_gradcam_for_test_set(model, test_loader, device, num_samples=10):
    """
    Generate Grad-CAM visualizations for test set samples
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to run on
        num_samples: Number of samples to visualize
    """
    # Get target layer (last convolutional layer)
    # For DenseNet121, it's features.denseblock4
    target_layer = model.densenet.features.denseblock4
    
    gradcam = GradCAM(model, target_layer)
    
    output_dir = Path('outputs/visualizations/gradcam')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    samples_processed = 0
    
    for batch in test_loader:
        if samples_processed >= num_samples:
            break
        
        images = batch['image'].to(device)
        labels = batch['label']
        filenames = batch['filename']
        
        for i in range(len(images)):
            if samples_processed >= num_samples:
                break
            
            # Get single image
            input_tensor = images[i:i+1]
            
            # Get original image (denormalize)
            orig_img = images[i].cpu().permute(1, 2, 0).numpy()
            orig_img = orig_img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            orig_img = np.clip(orig_img, 0, 1)
            
            # Generate Grad-CAM
            save_path = output_dir / f"gradcam_{filenames[i]}"
            gradcam.visualize(
                input_tensor,
                orig_img,
                target_class=labels[i].item(),
                save_path=save_path
            )
            
            samples_processed += 1
    
    print(f"\n✅ Generated {samples_processed} Grad-CAM visualizations")
```

---

### Step 3: Ensemble Learning

Create `src/ensemble.py`:

```python
import torch
import numpy as np
from ultralytics import YOLO
import cv2
from pathlib import Path

class EnsemblePredictor:
    """
    Ensemble predictions from DenseNet121 (classification) and YOLOv8 (localization)
    """
    def __init__(self, classification_model, yolo_model_path, device='cuda'):
        """
        Args:
            classification_model: Trained DenseNet121 model
            yolo_model_path: Path to trained YOLO weights
            device: Device to run on
        """
        self.classification_model = classification_model
        self.classification_model.eval()
        
        self.yolo_model = YOLO(yolo_model_path)
        self.device = device
    
    def predict_classification(self, image_tensor):
        """
        Get classification prediction
        
        Args:
            image_tensor: Preprocessed image tensor
            
        Returns:
            class_id, confidence
        """
        with torch.no_grad():
            output = self.classification_model(image_tensor.to(self.device))
            probs = torch.softmax(output, dim=1)
            confidence, predicted = probs.max(1)
        
        return predicted.item(), confidence.item()
    
    def predict_localization(self, image_path, conf_threshold=0.25):
        """
        Get YOLO localization predictions
        
        Args:
            image_path: Path to image file
            conf_threshold: Confidence threshold
            
        Returns:
            List of bounding boxes with confidences
        """
        results = self.yolo_model.predict(
            source=image_path,
            conf=conf_threshold,
            device=self.device,
            verbose=False
        )
        
        boxes = []
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                # Get box coordinates (xyxy format)
                xyxy = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].item()
                cls = int(box.cls[0].item())
                
                # Convert to xywh format
                x_min, y_min, x_max, y_max = xyxy
                width = x_max - x_min
                height = y_max - y_min
                
                boxes.append({
                    'x': x_min,
                    'y': y_min,
                    'width': width,
                    'height': height,
                    'confidence': conf,
                    'class': cls
                })
        
        return boxes
    
    def ensemble_predict(self, image_tensor, image_path, 
                        classification_weight=0.6, localization_weight=0.4):
        """
        Combined ensemble prediction
        
        Args:
            image_tensor: Preprocessed tensor for classification
            image_path: Path to image for YOLO
            classification_weight: Weight for classification score
            localization_weight: Weight for localization score
            
        Returns:
            final_prediction, bounding_boxes
        """
        # Get classification prediction
        cls_pred, cls_conf = self.predict_classification(image_tensor)
        
        # Get localization predictions
        boxes = self.predict_localization(image_path)
        
        # Ensemble logic
        if cls_pred == 0:  # Classified as Normal
            if len(boxes) == 0:
                # Both agree: Normal
                final_pred = 'normal'
                final_conf = cls_conf
            else:
                # Disagreement: Use weighted voting
                loc_conf = np.mean([b['confidence'] for b in boxes])
                weighted_score = (classification_weight * (1 - cls_conf) + 
                                localization_weight * loc_conf)
                
                if weighted_score > 0.5:
                    final_pred = 'pneumonia'
                    final_conf = weighted_score
                else:
                    final_pred = 'normal'
                    final_conf = 1 - weighted_score
        else:  # Classified as Pneumonia
            if len(boxes) > 0:
                # Both agree: Pneumonia
                final_pred = 'pneumonia'
                loc_conf = np.mean([b['confidence'] for b in boxes])
                final_conf = (classification_weight * cls_conf + 
                            localization_weight * loc_conf)
            else:
                # Disagreement
                final_pred = 'pneumonia' if cls_conf > 0.7 else 'normal'
                final_conf = cls_conf
        
        return {
            'prediction': final_pred,
            'confidence': final_conf,
            'classification': {'class': cls_pred, 'confidence': cls_conf},
            'boxes': boxes
        }
```

---

### Step 4: Post-Processing

Create `src/postprocessing.py`:

```python
import numpy as np
import torch
from torchvision.ops import nms

def apply_nms(boxes, scores, iou_threshold=0.5):
    """
    Apply Non-Maximum Suppression to remove duplicate boxes
    
    Args:
        boxes: Bounding boxes tensor (N, 4) - [x1, y1, x2, y2]
        scores: Confidence scores tensor (N,)
        iou_threshold: IoU threshold for NMS
        
    Returns:
        Indices of boxes to keep
    """
    if len(boxes) == 0:
        return []
    
    # Convert to torch tensors
    if not torch.is_tensor(boxes):
        boxes = torch.tensor(boxes, dtype=torch.float32)
    if not torch.is_tensor(scores):
        scores = torch.tensor(scores, dtype=torch.float32)
    
    # Apply NMS
    keep_indices = nms(boxes, scores, iou_threshold)
    
    return keep_indices.numpy()


def optimize_threshold(predictions, ground_truth, metric='f1'):
    """
    Find optimal confidence threshold
    
    Args:
        predictions: Array of prediction confidences
        ground_truth: Array of ground truth labels
        metric: Metric to optimize ('f1', 'accuracy', 'recall', 'precision')
        
    Returns:
        optimal_threshold, best_score
    """
    from sklearn.metrics import f1_score, accuracy_score, recall_score, precision_score
    
    thresholds = np.arange(0.1, 1.0, 0.05)
    best_score = 0
    optimal_threshold = 0.5
    
    for threshold in thresholds:
        pred_labels = (predictions >= threshold).astype(int)
        
        if metric == 'f1':
            score = f1_score(ground_truth, pred_labels, average='weighted')
        elif metric == 'accuracy':
            score = accuracy_score(ground_truth, pred_labels)
        elif metric == 'recall':
            score = recall_score(ground_truth, pred_labels, average='weighted')
        elif metric == 'precision':
            score = precision_score(ground_truth, pred_labels, average='weighted')
        
        if score > best_score:
            best_score = score
            optimal_threshold = threshold
    
    print(f"Optimal threshold: {optimal_threshold:.2f}")
    print(f"Best {metric}: {best_score:.4f}")
    
    return optimal_threshold, best_score


def refine_bounding_boxes(boxes, image_size=(640, 640), min_box_size=20):
    """
    Refine bounding boxes by removing too small boxes and clipping to image
    
    Args:
        boxes: List of box dictionaries
        image_size: Image dimensions (width, height)
        min_box_size: Minimum box dimension
        
    Returns:
        Refined boxes
    """
    refined_boxes = []
    img_w, img_h = image_size
    
    for box in boxes:
        x, y, w, h = box['x'], box['y'], box['width'], box['height']
        
        # Clip to image boundaries
        x = max(0, min(x, img_w))
        y = max(0, min(y, img_h))
        w = min(w, img_w - x)
        h = min(h, img_h - y)
        
        # Filter small boxes
        if w >= min_box_size and h >= min_box_size:
            box_refined = box.copy()
            box_refined.update({'x': x, 'y': y, 'width': w, 'height': h})
            refined_boxes.append(box_refined)
    
    return refined_boxes
```

---

### Step 5: Competition Format Predictions

Create `src/competition_predictions.py`:

```python
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import torch

def convert_to_competition_format(predictions_dict):
    """
    Convert predictions to RSNA competition format
    
    Args:
        predictions_dict: Dict with patientId as key and predictions as value
        
    Returns:
        DataFrame in competition format
    """
    submission_data = []
    
    for patient_id, pred_data in predictions_dict.items():
        # Get bounding boxes
        boxes = pred_data.get('boxes', [])
        
        if len(boxes) == 0:
            # No pneumonia detected
            prediction_string = ''
        else:
            # Format: confidence x y width height
            box_strings = []
            for box in boxes:
                conf = box['confidence']
                x = int(box['x'])
                y = int(box['y'])
                w = int(box['width'])
                h = int(box['height'])
                box_strings.append(f"{conf:.2f} {x} {y} {w} {h}")
            
            prediction_string = ' '.join(box_strings)
        
        submission_data.append({
            'patientId': patient_id,
            'PredictionString': prediction_string
        })
    
    submission_df = pd.DataFrame(submission_data)
    return submission_df


def generate_test_predictions(classification_model, yolo_model_path, 
                             test_metadata_csv, device='cuda',
                             output_path='outputs/submission.csv'):
    """
    Generate predictions for all test images
    
    Args:
        classification_model: Trained classification model
        yolo_model_path: Path to YOLO weights
        test_metadata_csv: Path to test metadata CSV
        device: Device to run on
        output_path: Path to save submission file
    """
    from src.ensemble import EnsemblePredictor
    from src.dataset import ChestXrayDataset
    from torch.utils.data import DataLoader
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    
    print("\n" + "=" * 60)
    print("GENERATING TEST SET PREDICTIONS")
    print("=" * 60)
    
    # Create ensemble predictor
    ensemble = EnsemblePredictor(classification_model, yolo_model_path, device)
    
    # Load test metadata
    test_df = pd.read_csv(test_metadata_csv)
    
    # Create test dataset
    test_transform = A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    test_dataset = ChestXrayDataset(test_metadata_csv, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    predictions_dict = {}
    
    print("\nProcessing test images...")
    for batch in tqdm(test_loader):
        image_tensor = batch['image']
        filename = batch['filename'][0]
        
        # Get patient ID from filename
        patient_id = Path(filename).stem
        
        # Get full image path
        image_path = test_df[test_df['filename'] == filename]['filepath'].values[0]
        
        # Ensemble prediction
        result = ensemble.ensemble_predict(image_tensor, image_path)
        
        predictions_dict[patient_id] = result
    
    # Convert to competition format
    submission_df = convert_to_competition_format(predictions_dict)
    
    # Save submission file
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(output_path, index=False)
    
    print(f"\n✅ Predictions saved to: {output_path}")
    print(f"Total predictions: {len(submission_df)}")
    print(f"Pneumonia detected: {(submission_df['PredictionString'] != '').sum()}")
    print(f"Normal cases: {(submission_df['PredictionString'] == '').sum()}")
    
    return submission_df, predictions_dict
```

---