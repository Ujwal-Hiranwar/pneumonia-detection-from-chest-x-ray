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
    
    def resize_and_normalize(self, image_path, target_size=(224, 224)):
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

        # Step 1: Convert DICOM to PNG if necessary
        print("\n[1/5] Checking for DICOM files and converting to PNG...")
        for class_name in self.config['data']['classes']:
            class_path = self.raw_path / class_name
            if any(class_path.glob('*.dcm')):
                print(f"Found DICOM files in '{class_path}', converting...")
                self.convert_dicom_to_png(class_path, class_path)
            else:
                print(f"No DICOM files found in '{class_path}', skipping conversion.")

        # Step 2: Create metadata
        print("\n[2/5] Creating metadata...")
        df = self.create_metadata()
        
        if df.empty:
            print("\n\nERROR: Metadata is empty. No PNG, JPG, or JPEG images were found in data/raw.")
            print("Please ensure your images are in the correct folders and have the correct extensions.")
            print("=" * 60)
            return

        # Step 3: Split data
        print("\n[3/5] Splitting data...")
        train_df, val_df, test_df = self.train_val_test_split(df)
        
        # Step 4: Process and save images
        print("\n[4/5] Processing images...")
        self.process_and_save_images(train_df, 'train')
        self.process_and_save_images(val_df, 'val')
        self.process_and_save_images(test_df, 'test')
        
        # Step 5: Save split information
        print("\n[5/5] Saving split information...")
        train_df.to_csv(self.processed_path / 'train_metadata.csv', index=False)
        val_df.to_csv(self.processed_path / 'val_metadata.csv', index=False)
        test_df.to_csv(self.processed_path / 'test_metadata.csv', index=False)
        
        print("\n" + "=" * 60)
        print("PREPROCESSING COMPLETE!")
        print("=" * 60)
        print(f"\nProcessed images saved to: {self.processed_path}")
