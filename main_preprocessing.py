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
