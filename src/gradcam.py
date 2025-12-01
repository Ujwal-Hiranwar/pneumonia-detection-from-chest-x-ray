import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for model explainability
    """
    def __init__(self, model, target_layer):
        """
        Args:
            model: Trained model
            target_layer: Layer to compute gradients from
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image, target_class=None):
        """
        Generate CAM for given input
        
        Args:
            input_image: Input tensor (1, C, H, W)
            target_class: Target class index (if None, use predicted class)
            
        Returns:
            CAM heatmap
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Generate CAM
        gradients = self.gradients[0]
        activations = self.activations[0]
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2), keepdim=True)
        
        # Weighted combination of activation maps
        cam = (weights * activations).sum(dim=0)
        
        # ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()
    
    def visualize(self, input_image, original_image, target_class=None, 
                  save_path=None, alpha=0.4):
        """
        Visualize Grad-CAM overlay
        
        Args:
            input_image: Preprocessed input tensor
            original_image: Original image (numpy array)
            target_class: Target class for CAM
            save_path: Path to save visualization
            alpha: Overlay transparency
        """
        # Generate CAM
        cam = self.generate_cam(input_image, target_class)
        
        # Resize CAM to original image size
        h, w = original_image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Convert CAM to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Normalize original image
        if original_image.max() <= 1.0:
            original_image = (original_image * 255).astype(np.uint8)
        
        # Overlay heatmap on original image
        overlay = cv2.addWeighted(original_image, 1-alpha, heatmap, alpha, 0)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(cam_resized, cmap='jet')
        axes[1].set_title('Grad-CAM')
        axes[1].axis('off')
        
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Grad-CAM saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        return overlay

def generate_gradcam_for_test_set(model, test_loader, device, num_samples=10):
    """
    Generate Grad-CAM visualizations for test set samples
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to run on
        num_samples: Number of samples to visualize
    """
    # Get target layer (last convolutional layer)
    # For DenseNet121, it's features.denseblock4
    target_layer = model.densenet.features.denseblock4
    
    gradcam = GradCAM(model, target_layer)
    
    output_dir = Path('outputs/visualizations/gradcam')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    samples_processed = 0
    
    for batch in test_loader:
        if samples_processed >= num_samples:
            break
        
        images = batch['image'].to(device)
        labels = batch['label']
        filenames = batch['filename']
        
        for i in range(len(images)):
            if samples_processed >= num_samples:
                break
            
            # Get single image
            input_tensor = images[i:i+1]
            
            # Get original image (denormalize)
            orig_img = images[i].cpu().permute(1, 2, 0).numpy()
            orig_img = orig_img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            orig_img = np.clip(orig_img, 0, 1)
            
            # Generate Grad-CAM
            save_path = output_dir / f"gradcam_{filenames[i]}"
            gradcam.visualize(
                input_tensor,
                orig_img,
                target_class=labels[i].item(),
                save_path=save_path
            )
            
            samples_processed += 1
    
    print(f"\n✅ Generated {samples_processed} Grad-CAM visualizations")