import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: Weighting factor for class balance
            gamma: Focusing parameter
            reduction: 'mean' or 'sum'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predictions (batch_size, num_classes)
            targets: Ground truth labels (batch_size)
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted Cross Entropy Loss for class imbalance
    """
    def __init__(self, weights=None):
        """
        Args:
            weights: Class weights (tensor)
        """
        super(WeightedCrossEntropyLoss, self).__init__()
        self.weights = weights
    
    def forward(self, inputs, targets):
        return F.cross_entropy(inputs, targets, weight=self.weights)


class IoULoss(nn.Module):
    """
    IoU Loss for bounding box regression
    """
    def __init__(self, reduction='mean'):
        super(IoULoss, self).__init__()
        self.reduction = reduction
    
    def forward(self, pred_boxes, target_boxes):
        """
        Args:
            pred_boxes: Predicted boxes (N, 4) - [x1, y1, x2, y2]
            target_boxes: Target boxes (N, 4) - [x1, y1, x2, y2]
        """
        # Calculate intersection
        x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
        y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
        x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
        y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])
        
        intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
        
        # Calculate union
        pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
        target_area = (target_boxes[:, 2] - target_boxes[:, 0]) * (target_boxes[:, 3] - target_boxes[:, 1])
        union = pred_area + target_area - intersection
        
        # Calculate IoU
        iou = intersection / (union + 1e-6)
        
        # IoU loss
        loss = 1 - iou
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class GIoULoss(nn.Module):
    """
    Generalized IoU Loss for better bounding box regression
    """
    def __init__(self, reduction='mean'):
        super(GIoULoss, self).__init__()
        self.reduction = reduction
    
    def forward(self, pred_boxes, target_boxes):
        """
        Args:
            pred_boxes: Predicted boxes (N, 4) - [x1, y1, x2, y2]
            target_boxes: Target boxes (N, 4) - [x1, y1, x2, y2]
        """
        # Calculate IoU
        x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
        y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
        x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
        y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])
        
        intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
        
        pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
        target_area = (target_boxes[:, 2] - target_boxes[:, 0]) * (target_boxes[:, 3] - target_boxes[:, 1])
        union = pred_area + target_area - intersection
        
        iou = intersection / (union + 1e-6)
        
        # Calculate smallest enclosing box
        c_x1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
        c_y1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
        c_x2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
        c_y2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])
        
        c_area = (c_x2 - c_x1) * (c_y2 - c_y1)
        
        # GIoU
        giou = iou - (c_area - union) / (c_area + 1e-6)
        
        # GIoU loss
        loss = 1 - giou
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CombinedLoss(nn.Module):
    """
    Combined loss for multi-task learning (classification + localization)
    """
    def __init__(self, classification_weight=1.0, localization_weight=1.0):
        super(CombinedLoss, self).__init__()
        self.classification_weight = classification_weight
        self.localization_weight = localization_weight
        
        self.classification_loss = FocalLoss()
        self.localization_loss = GIoULoss()
    
    def forward(self, cls_pred, cls_target, box_pred=None, box_target=None):
        """
        Args:
            cls_pred: Classification predictions
            cls_target: Classification targets
            box_pred: Bounding box predictions (optional)
            box_target: Bounding box targets (optional)
        """
        # Classification loss
        cls_loss = self.classification_loss(cls_pred, cls_target)
        
        # Localization loss (if boxes provided)
        if box_pred is not None and box_target is not None:
            loc_loss = self.localization_loss(box_pred, box_target)
            total_loss = self.classification_weight * cls_loss + \
                        self.localization_weight * loc_loss
            return total_loss, cls_loss, loc_loss
        
        return cls_loss