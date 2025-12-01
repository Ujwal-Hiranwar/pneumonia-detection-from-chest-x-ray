
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import yaml

def create_yolo_labels(config_path='config.yaml'):
    """
    Reads the RSNA bounding box CSV and converts the data into YOLO .txt format.
    
    This function processes 'stage_2_train_labels.csv', calculates normalized
    bounding box coordinates, and saves them as individual .txt files
    in the corresponding 'train', 'val', or 'test' label directories.
    """
    print("=" * 60)
    print("Starting YOLO Label Creation")
    print("=" * 60)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Paths
    processed_path = Path(config['paths']['processed_data'])
    labels_path = processed_path / 'labels'
    images_path = processed_path / 'images'
    csv_path = Path('./stage_2_train_labels.csv')

    if not csv_path.exists():
        print(f"ERROR: The required CSV file was not found at {csv_path}")
        print("Please make sure 'stage_2_train_labels.csv' is in the project root directory.")
        return

    # Load the bounding box data
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")

    # Filter for rows that have bounding box information
    df_boxes = df[df['Target'] == 1].copy()
    print(f"Found {len(df_boxes)} bounding box entries.")

    # The original DICOM images are 1024x1024. We need this for normalization.
    ORIGINAL_IMG_SIZE = 1024.0

    # Convert absolute pixel coordinates to normalized YOLO format
    # YOLO format: <class_id> <x_center> <y_center> <width> <height>
    df_boxes['x_center'] = (df_boxes['x'] + df_boxes['width'] / 2) / ORIGINAL_IMG_SIZE
    df_boxes['y_center'] = (df_boxes['y'] + df_boxes['height'] / 2) / ORIGINAL_IMG_SIZE
    df_boxes['norm_width'] = df_boxes['width'] / ORIGINAL_IMG_SIZE
    df_boxes['norm_height'] = df_boxes['height'] / ORIGINAL_IMG_SIZE

    # The class ID for 'pneumonia' is 1
    df_boxes['class_id'] = 1

    print("Normalized bounding box coordinates calculated.")

    # Group boxes by patientId to handle multiple boxes per image
    grouped = df_boxes.groupby('patientId')
    
    file_creation_count = 0
    # Iterate through each image/patientId and create the corresponding label file
    for patient_id, group in tqdm(grouped, desc="Creating YOLO label files"):
        
        # Determine which split (train/val/test) the image belongs to
        split_dir = None
        for split in ['train', 'val', 'test']:
            # The image could be in the 'normal' or 'pneumonia' folder
            if (images_path / split / 'pneumonia' / f"{patient_id}.png").exists() or \
               (images_path / split / 'normal' / f"{patient_id}.png").exists():
                split_dir = split
                break
        
        if split_dir:
            # Prepare the content for the .txt file
            yolo_content = []
            for _, row in group.iterrows():
                yolo_line = f"{row['class_id']} {row['x_center']:.6f} {row['y_center']:.6f} {row['norm_width']:.6f} {row['norm_height']:.6f}"
                yolo_content.append(yolo_line)

            # Write the .txt file
            label_file_path = labels_path / split_dir / f"{patient_id}.txt"
            with open(label_file_path, 'w') as f:
                f.write("\n".join(yolo_content))
            file_creation_count += 1

    print(f"\nSuccessfully created {file_creation_count} YOLO label files.")
    print("=" * 60)
    print("YOLO Label Creation Complete!")
    print("=" * 60)


if __name__ == '__main__':
    create_yolo_labels()
