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
    print(f"\nUnique image formats: {unique_formats}")
    print(f"\nSize distribution:")
    
    from collections import Counter
    size_counts = Counter(sizes)
    for size, count in size_counts.items():
        print(f"  {size}: {count} images")
