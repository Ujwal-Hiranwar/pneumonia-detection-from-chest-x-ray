
import shutil
from pathlib import Path
import yaml
from tqdm import tqdm

def restructure_for_yolo(config_path='config.yaml'):
    """
    Restructures the processed data folders to be compatible with YOLOv8.

    YOLOv8 expects a flat structure for each split (train/val/test), with
    images in an 'images' folder and labels in a 'labels' folder.
    This script moves files from the class-based subdirectories (e.g., 'normal',
    'pneumonia') into the parent split folder.
    """
    print("=" * 60)
    print("Restructuring data folders for YOLOv8 compatibility")
    print("=" * 60)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    processed_path = Path(config['paths']['processed_data'])
    images_path = processed_path / 'images'

    splits = ['train', 'val', 'test']
    classes = config['data']['classes']

    for split in splits:
        source_base_dir = images_path / split
        target_dir = source_base_dir

        if not source_base_dir.exists():
            print(f"Warning: Directory not found, skipping: {source_base_dir}")
            continue

        print(f"Processing split: '{split}'")
        # Move files from each class subdirectory to the parent split directory
        for class_name in classes:
            class_dir = source_base_dir / class_name
            if class_dir.exists():
                files_to_move = list(class_dir.glob('*.png')) + \
                                list(class_dir.glob('*.jpg')) + \
                                list(class_dir.glob('*.jpeg'))
                
                for f in tqdm(files_to_move, desc=f"  Moving '{class_name}' files"):
                    shutil.move(str(f), str(target_dir / f.name))
                
                # Remove the now-empty class directory
                try:
                    class_dir.rmdir()
                except OSError as e:
                    print(f"Could not remove {class_dir}, it might not be empty: {e}")
            else:
                print(f"  - Subdirectory '{class_name}' not found, skipping.")

    print("\nRestructuring complete!")
    print("=" * 60)

if __name__ == '__main__':
    restructure_for_yolo()
