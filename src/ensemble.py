import torch
import numpy as np
from ultralytics import YOLO
import cv2
from pathlib import Path

class EnsemblePredictor:
    """
    Ensemble predictions from DenseNet121 (classification) and YOLOv8 (localization)
    """
    def __init__(self, classification_model, yolo_model_path, device='cuda'):
        """
        Args:
            classification_model: Trained DenseNet121 model
            yolo_model_path: Path to trained YOLO weights
            device: Device to run on
        """
        self.classification_model = classification_model
        self.classification_model.eval()
        
        self.yolo_model = YOLO(yolo_model_path)
        self.device = device
    
    def predict_classification(self, image_tensor):
        """
        Get classification prediction
        
        Args:
            image_tensor: Preprocessed image tensor
            
        Returns:
            class_id, confidence
        """
        with torch.no_grad():
            output = self.classification_model(image_tensor.to(self.device))
            probs = torch.softmax(output, dim=1)
            confidence, predicted = probs.max(1)
        
        return predicted.item(), confidence.item()
    
    def predict_localization(self, image_path, conf_threshold=0.25):
        """
        Get YOLO localization predictions
        
        Args:
            image_path: Path to image file
            conf_threshold: Confidence threshold
            
        Returns:
            List of bounding boxes with confidences
        """
        results = self.yolo_model.predict(
            source=image_path,
            conf=conf_threshold,
            device=self.device,
            verbose=False
        )
        
        boxes = []
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                # Get box coordinates (xyxy format)
                xyxy = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].item()
                cls = int(box.cls[0].item())
                
                # Convert to xywh format
                x_min, y_min, x_max, y_max = xyxy
                width = x_max - x_min
                height = y_max - y_min
                
                boxes.append({
                    'x': x_min,
                    'y': y_min,
                    'width': width,
                    'height': height,
                    'confidence': conf,
                    'class': cls
                })
        
        return boxes
    
    def ensemble_predict(self, image_tensor, image_path, 
                        classification_weight=0.6, localization_weight=0.4):
        """
        Combined ensemble prediction
        
        Args:
            image_tensor: Preprocessed tensor for classification
            image_path: Path to image for YOLO
            classification_weight: Weight for classification score
            localization_weight: Weight for localization score
            
        Returns:
            final_prediction, bounding_boxes
        """
        # Get classification prediction
        cls_pred, cls_conf = self.predict_classification(image_tensor)
        
        # Get localization predictions
        boxes = self.predict_localization(image_path)
        
        # Ensemble logic
        if cls_pred == 0:  # Classified as Normal
            if len(boxes) == 0:
                # Both agree: Normal
                final_pred = 'normal'
                final_conf = cls_conf
            else:
                # Disagreement: Use weighted voting
                loc_conf = np.mean([b['confidence'] for b in boxes])
                weighted_score = (classification_weight * (1 - cls_conf) + 
                                localization_weight * loc_conf)
                
                if weighted_score > 0.5:
                    final_pred = 'pneumonia'
                    final_conf = weighted_score
                else:
                    final_pred = 'normal'
                    final_conf = 1 - weighted_score
        else:  # Classified as Pneumonia
            if len(boxes) > 0:
                # Both agree: Pneumonia
                final_pred = 'pneumonia'
                loc_conf = np.mean([b['confidence'] for b in boxes])
                final_conf = (classification_weight * cls_conf + 
                            localization_weight * loc_conf)
            else:
                # Disagreement
                final_pred = 'pneumonia' if cls_conf > 0.7 else 'normal'
                final_conf = cls_conf
        
        return {
            'prediction': final_pred,
            'confidence': final_conf,
            'classification': {'class': cls_pred, 'confidence': cls_conf},
            'boxes': boxes
        }