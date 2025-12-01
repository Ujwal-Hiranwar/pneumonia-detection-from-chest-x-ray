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
