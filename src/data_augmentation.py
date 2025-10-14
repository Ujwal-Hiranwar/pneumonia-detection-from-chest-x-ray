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