
import argparse
from pathlib import Path
import torch
import cv2
import numpy as np
import yaml
from PIL import Image

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent))

from src.models_classification import DenseNet121Classifier
from src.yolo_trainer import YOLOv8Trainer
from src.gradcam import GradCAM

def preprocess_image_for_classifier(image_path, target_size=(640, 640)):
    """Load and preprocess a single image for the DenseNet classifier."""
    # Load with PIL to get RGB
    image = Image.open(image_path).convert('RGB')
    image = image.resize(target_size, Image.LANCZOS)
    
    # Convert to numpy array and normalize
    image_array = np.array(image, dtype=np.float32) / 255.0
    
    # Use ImageNet stats from config
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_array = (image_array - mean) / std
    
    # Convert to tensor and add batch dimension
    image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
    return image_tensor

def predict_single_image(image_path):
    """
    Runs a full prediction pipeline on a single image:
    1. Gets bounding boxes from YOLOv8.
    2. Gets a classification from DenseNet121.
    3. Generates a Grad-CAM heatmap from DenseNet121.
    """
    print("=" * 60)
    print(f"Running prediction on: {image_path}")
    print("=" * 60)

    # --- Configuration and Paths ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    yolo_checkpoint = Path('models/yolov8/pneumonia_detection/weights/best.pt')
    # NOTE: The script assumes the best classification model will be saved with this name.
    # You may need to update this path when you train the classifier.
    classifier_checkpoint = Path('models/densenet121/best_model_epoch_1.pth') 

    # --- 1. Bounding Box Prediction (YOLOv8) ---
    print("\n[1/3] Running YOLOv8 for localization...")
    if not yolo_checkpoint.exists():
        print(f"WARNING: YOLOv8 checkpoint not found at {yolo_checkpoint}")
        print("Skipping bounding box prediction.")
    else:
        yolo_trainer = YOLOv8Trainer(config_path='config.yaml', checkpoint_path=str(yolo_checkpoint))
        yolo_results = yolo_trainer.predict(source=image_path)
        num_boxes = len(yolo_results[0].boxes) if yolo_results else 0
        print(f"Found {num_boxes} potential bounding boxes.")
        print(f"Localization result saved in: outputs/predictions/yolov8/")

    # --- 2. Classification and Heatmap (DenseNet121 + Grad-CAM) ---
    print("\n[2/3] Running DenseNet121 for classification...")
    if not classifier_checkpoint.exists():
        print(f"WARNING: DenseNet121 checkpoint not found at {classifier_checkpoint}")
        print("Have you trained the classification model (Option 1) yet?")
        print("Skipping classification and heatmap generation.")
    else:
        # Load model
        model = DenseNet121Classifier(
            num_classes=config['models']['densenet121']['num_classes'],
            pretrained=False,
            attention_type=config['attention']['type']
        )
        checkpoint = torch.load(classifier_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()

        # Preprocess image and get prediction
        input_tensor = preprocess_image_for_classifier(image_path).to(device)
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)
            confidence, predicted_class_idx = probs.max(1)
        
        class_names = ['Normal', 'Pneumonia']
        predicted_class_name = class_names[predicted_class_idx.item()]
        print(f"Classification result: {predicted_class_name} (Confidence: {confidence.item():.2%})")

        # --- 3. Grad-CAM Heatmap Generation ---
        print("\n[3/3] Generating Grad-CAM heatmap...")
        target_layer = model.densenet.features.denseblock4
        gradcam = GradCAM(model, target_layer)
        
        # Load original image for visualization
        original_image = np.array(Image.open(image_path).convert('RGB'))
        
        save_path = Path(f"outputs/visualizations/gradcam/gradcam_{Path(image_path).name}")
        gradcam.visualize(
            input_tensor,
            original_image,
            target_class=predicted_class_idx.item(),
            save_path=save_path
        )

    print("\n" + "=" * 60)
    print("Prediction complete.")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run pneumonia detection prediction on a single image.")
    parser.add_argument('--image', type=str, required=True, help="Path to the input X-ray image.")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image not found at {image_path}")
    else:
        predict_single_image(image_path)
