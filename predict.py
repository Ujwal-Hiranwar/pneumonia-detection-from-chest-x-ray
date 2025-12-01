
import glob
import os
try:
    import cv2
except ImportError:
    print("Error: The 'opencv-python' package is not installed.")
    print("Please install the required dependencies by running:")
    print("pip install -r requirements.txt")
    exit()
import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image
import yaml

# Placeholder GradCAM and helper functions remain the same
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        output = self.model(x)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        one_hot = torch.zeros_like(output)
        one_hot[:, class_idx] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        gradients = self.gradients[0].mean(dim=[1, 2], keepdim=True)
        activations = self.activations[0]

        heatmap = torch.sum(activations * gradients, dim=0)
        heatmap = torch.relu(heatmap)
        # Add a small epsilon to avoid division by zero
        heatmap /= torch.max(heatmap) + 1e-8

        return heatmap.cpu().detach().numpy()


def preprocess_image(image_path, target_size):
    image = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def visualize_gradcam(image_path, heatmap, output_path):
    img = cv2.imread(image_path)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = heatmap * 0.4 + img
    cv2.imwrite(output_path, superimposed_img)


def main(image_path_arg, output_path_arg):
    # Load config
    config_path = 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Load classification model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = len(config['data']['classes'])

    # Initialize DenseNet121 with pretrained weights
    classification_model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)

    # Modify the classifier layer to match the number of classes in the config
    num_ftrs = classification_model.classifier.in_features
    classification_model.classifier = torch.nn.Linear(num_ftrs, num_classes)

    # Load the state dictionary from the saved model file
    model_dir = os.path.join(config['paths']['models'], 'densenet121')
    model_path = sorted(glob.glob(os.path.join(model_dir, 'best_model_epoch_*.pth')))[-1]
    state_dict = torch.load(model_path, map_location=device)

    # If the state_dict was saved with a 'model_state_dict' key, use that
    # Otherwise, assume the state_dict contains the model's parameters directly
    if 'model_state_dict' in state_dict:
         state_dict = state_dict['model_state_dict']

    # Filter out unexpected keys (if any) by only loading keys that are present in the model
    model_state_dict = classification_model.state_dict()
    pretrained_dict = {k: v for k, v in state_dict.items() if k in model_state_dict}
    model_state_dict.update(pretrained_dict)
    classification_model.load_state_dict(model_state_dict)


    classification_model.eval()
    classification_model.to(device)

    # Preprocess image
    target_size = tuple(config['preprocessing']['target_size'])
    input_tensor = preprocess_image(image_path_arg, target_size).to(device)

    # Get the predicted class index
    with torch.no_grad():
        output = classification_model(input_tensor)
        _, predicted_class_idx = torch.max(output, 1)
        predicted_class_idx = predicted_class_idx.item()


    # Generate Grad-CAM for the predicted class
    # Assuming the target layer is the last convolutional layer before the classifier
    # For DenseNet121, a common target is the last convolution in the final dense block
    target_layer = classification_model.features.denseblock4.denselayer16.conv2

    # Check if the target layer exists in the loaded model and is a valid layer for Grad-CAM
    if not isinstance(target_layer, torch.nn.Conv2d) and not isinstance(target_layer, torch.nn.Module):
        print(f"Error: Configured target layer is not a valid convolutional layer for Grad-CAM. Attempting to find a suitable layer.")
        # Attempt to find a suitable convolutional layer automatically
        target_layer = None
        for name, module in classification_model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                target_layer = module
                print(f"Using found convolutional layer for Grad-CAM: {name}")
                break
        if target_layer is None:
             print("Error: Could not find any convolutional layer in the model for Grad-CAM.")
             return # Exit if no suitable layer is found

    gradcam = GradCAM(classification_model, target_layer)
    heatmap = gradcam(input_tensor, class_idx=predicted_class_idx)

    # Create output directory if it doesn't exist
    output_dir_local = os.path.dirname(output_path_arg)
    os.makedirs(output_dir_local, exist_ok=True)

    # Visualize and save Grad-CAM
    visualize_gradcam(image_path_arg, heatmap, output_path_arg)

    print(f"Grad-CAM visualization saved to: {output_path_arg}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run pneumonia detection prediction on a single image.")
    parser.add_argument('--image', type=str, required=True, help="Path to the input X-ray image.")
    parser.add_argument('--output_path', type=str, required=True, help="Path to save the output Grad-CAM image.")
    args = parser.parse_args()

    # Pass parsed arguments to the main function
    main(args.image, args.output_path)
