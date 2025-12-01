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