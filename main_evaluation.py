"""
Main script to run Phase 3: Model Evaluation, Prediction, and Visualization
"""

import sys
from pathlib import Path
import torch
import yaml
from glob import glob

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.dataset import get_dataloaders
from src.models_classification import DenseNet121Classifier
from src.evaluator import ModelEvaluator
from src.yolo_trainer import YOLOv8Trainer
from src.gradcam import generate_gradcam_for_test_set
from src.competition_predictions import generate_test_predictions
from src.utils import set_seed

def main():
    """Run Phase 3 evaluation pipeline"""
    
    print("\n" + "=" * 70)
    print(" " * 10 + "PNEUMONIA DETECTION - PHASE 3: FULL EVALUATION")
    print("=" * 70)
    
    set_seed(42)
    
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # --- Part 1: Evaluate Classification Model ---
    print("\n" + "=" * 70)
    print(" " * 15 + "PART 1: EVALUATING CLASSIFICATION MODEL")
    print("=" * 70 + "\n")
    
    _, _, test_loader = get_dataloaders(
        config_path='config.yaml',
        batch_size=config['training']['batch_size'],
        num_workers=4
    )
    
    classification_model = DenseNet121Classifier(
        num_classes=config['models']['densenet121']['num_classes'],
        pretrained=False,
        attention_type=config['attention']['type']
    )
    
    model_dir = Path(config['paths']['models']) / 'densenet121'
    best_model_path = sorted(glob(str(model_dir / 'best_model_epoch_*.pth')))[-1]
    
    if not best_model_path:
        print(f"ERROR: No trained classification model found in {model_dir}")
        return
        
    checkpoint = torch.load(best_model_path, map_location=device)
    classification_model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded classification model from: {best_model_path}")
    
    evaluator = ModelEvaluator(model=classification_model, test_loader=test_loader, device=device)
    evaluator.evaluate()

    # --- Part 2: Evaluate Localization Model (YOLOv8) ---
    print("\n" + "=" * 70)
    print(" " * 15 + "PART 2: EVALUATING LOCALIZATION MODEL (YOLOv8)")
    print("=" * 70 + "\n")
    
    yolo_trainer = YOLOv8Trainer(config_path='config.yaml')
    yolo_model_path = 'models/yolov8_pneumonia_detection/weights/best.pt'
    if not Path(yolo_model_path).exists():
        print("⚠️ Warning: No trained YOLOv8 model found. Skipping YOLO evaluation.")
    else:
        from ultralytics import YOLO
        yolo_model = YOLO(yolo_model_path)
        
        # Prepare data yaml
        data_yaml_path = 'data/yolo_data.yaml'
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        data_config = {
            'path': str(Path(config['paths']['processed_data']).absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'names': dict(enumerate(config['data']['classes'])),
            'nc': len(config['data']['classes'])
        }
        with open(data_yaml_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)

        yolo_model.val(data=data_yaml_path, device=device, plots=True)

    # --- Part 3: Generate Grad-CAM Visualizations ---
    print("\n" + "=" * 70)
    print(" " * 15 + "PART 3: GENERATING GRAD-CAM VISUALIZATIONS")
    print("=" * 70 + "\n")
    
    generate_gradcam_for_test_set(classification_model, test_loader, device, num_samples=10)

    # --- Part 4: Generate Ensemble Predictions for Competition ---
    print("\n" + "=" * 70)
    print(" " * 15 + "PART 4: GENERATING ENSEMBLE PREDICTIONS")
    print("=" * 70 + "\n")
    
    generate_test_predictions(
        classification_model=classification_model,
        yolo_model_path=yolo_model_path,
        test_metadata_csv='data/processed/test_metadata.csv',
        device=device,
        output_path='outputs/submission.csv'
    )
    
    print("\n" + "=" * 70)
    print(" " * 20 + "PHASE 3 COMPLETE!")
    print("=" * 70)
    print("\n✅ All evaluation, visualization, and prediction tasks are finished.")
    print("  - Classification metrics are in the console.")
    print("  - YOLOv8 validation results are in the console and `runs/detect/val`.")
    print("  - Grad-CAM images are in: `outputs/visualizations/gradcam/`")
    print("  - Final competition file is at: `outputs/submission.csv`")

if __name__ == "__main__":
    main()