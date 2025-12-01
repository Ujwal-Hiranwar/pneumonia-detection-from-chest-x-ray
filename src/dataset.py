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
