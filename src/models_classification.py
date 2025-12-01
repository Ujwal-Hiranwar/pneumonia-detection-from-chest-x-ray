import torch
import torch.nn as nn
import torchvision.models as models
from src.attention_modules import SEBlock, CBAM

class DenseNet121Classifier(nn.Module):
    """
    DenseNet121 with Attention for Pneumonia Classification
    """
    def __init__(self, num_classes=2, pretrained=True, attention_type='se'):
        """
        Args:
            num_classes: Number of output classes
            pretrained: Use ImageNet pretrained weights
            attention_type: 'se', 'cbam', or None
        """
        super(DenseNet121Classifier, self).__init__()
        
        # Load pretrained DenseNet121
        self.densenet = models.densenet121(pretrained=pretrained)
        
        # Get number of features
        num_features = self.densenet.classifier.in_features
        
        # Remove original classifier
        self.densenet.classifier = nn.Identity()
        
        # Add attention mechanism
        self.attention_type = attention_type
        if attention_type == 'se':
            self.attention = SEBlock(num_features)
        elif attention_type == 'cbam':
            self.attention = CBAM(num_features)
        else:
            self.attention = None
        
        # Custom classifier with dropout
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        # Extract features
        features = self.densenet.features(x)
        
        # Apply attention
        if self.attention is not None:
            features = self.attention(features)
        
        # Global average pooling
        out = nn.functional.adaptive_avg_pool2d(features, (1, 1))
        out = torch.flatten(out, 1)
        
        # Classification
        out = self.classifier(out)
        
        return out
    
    def extract_features(self, x):
        """Extract features for visualization"""
        features = self.densenet.features(x)
        if self.attention is not None:
            features = self.attention(features)
        return features


class ResNet50Classifier(nn.Module):
    """
    ResNet50 with Attention for Pneumonia Classification (Alternative)
    """
    def __init__(self, num_classes=2, pretrained=True, attention_type='se'):
        super(ResNet50Classifier, self).__init__()
        
        # Load pretrained ResNet50
        self.resnet = models.resnet50(pretrained=pretrained)
        
        # Get number of features
        num_features = self.resnet.fc.in_features
        
        # Remove original fc layer
        self.resnet.fc = nn.Identity()
        
        # Add attention
        self.attention_type = attention_type
        if attention_type == 'se':
            self.attention = SEBlock(num_features)
        elif attention_type == 'cbam':
            self.attention = CBAM(num_features)
        else:
            self.attention = None
        
        # Custom classifier
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        # Extract features
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)
        
        # Apply attention
        if self.attention is not None:
            x = self.attention(x)
        
        # Global average pooling
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        
        # Classification
        x = self.classifier(x)
        
        return x