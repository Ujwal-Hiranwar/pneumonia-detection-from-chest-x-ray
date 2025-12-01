from ultralytics import YOLO
import yaml
from pathlib import Path
import torch

class YOLOv8Trainer:
    """
    Trainer for YOLOv8 pneumonia localization
    """
    def __init__(self, config_path='config.yaml', checkpoint_path=None):
        """
        Args:
            config_path: Path to configuration file
            checkpoint_path: Path to a model checkpoint to resume from.
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        if checkpoint_path:
            # Load from a checkpoint to resume training
            self.model = YOLO(checkpoint_path)
        else:
            # Initialize a new model from a base pre-trained model
            model_size = self.config['models']['yolov8']['model_size']
            self.model = YOLO(f'yolov8{model_size}.pt')  # n, s, m, l, x
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    def prepare_yolo_data_yaml(self, output_path='data/yolo_data.yaml'):
        """
        Prepare YOLO data configuration file
        
        Args:
            output_path: Path to save YOLO data config
        """
        data_config = {
            'path': str(Path('data/processed').absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'names': {
                0: 'normal',
                1: 'pneumonia'
            },
            'nc': 2  # number of classes
        }
        
        with open(output_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        print(f"YOLO data config saved to: {output_path}")
        return output_path
    
    def train(self, epochs=100, img_size=224, batch_size=8, data_yaml='data/yolo_data.yaml'):
        """
        Train YOLOv8 model
        
        Args:
            epochs: Number of training epochs
            img_size: Input image size
            batch_size: Batch size
            data_yaml: Path to YOLO data configuration
        """
        print("\n" + "=" * 60)
        print("YOLOv8 TRAINING - PNEUMONIA LOCALIZATION")
        print("=" * 60 + "\n")
        
        # Train model
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            device=self.device,
            project='models',
            name='yolov8_pneumonia_detection',
            exist_ok=True,
            optimizer='AdamW',
            lr0=0.001,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            box=7.5,
            cls=0.5,
            dfl=1.5,
            plots=True,
            save=True,
            save_period=10,
            cache=False,
            workers=0,
            verbose=True
        )
        
        print("\n" + "=" * 60)
        print("YOLOv8 TRAINING COMPLETED!")
        print("=" * 60)
        
        return results
    
    def validate(self, data_yaml='data/yolo_data.yaml'):
        """Validate YOLOv8 model"""
        results = self.model.val(
            data=data_yaml,
            device=self.device,
            plots=True
        )
        return results
    
    def predict(self, source, save=True, conf=0.25):
        """
        Make predictions with YOLOv8
        
        Args:
            source: Image path or directory
            save: Save results
            conf: Confidence threshold
        """
        results = self.model.predict(
            source=source,
            save=save,
            conf=conf,
            device=self.device,
            project='outputs/predictions',
            name='yolov8'
        )
        return results
    
    def export(self, format='onnx'):
        """Export model to different formats"""
        self.model.export(format=format)
