import numpy as np
import torch
from torchvision.ops import nms

def apply_nms(boxes, scores, iou_threshold=0.5):
    """
    Apply Non-Maximum Suppression to remove duplicate boxes
    
    Args:
        boxes: Bounding boxes tensor (N, 4) - [x1, y1, x2, y2]
        scores: Confidence scores tensor (N,)
        iou_threshold: IoU threshold for NMS
        
    Returns:
        Indices of boxes to keep
    """
    if len(boxes) == 0:
        return []
    
    # Convert to torch tensors
    if not torch.is_tensor(boxes):
        boxes = torch.tensor(boxes, dtype=torch.float32)
    if not torch.is_tensor(scores):
        scores = torch.tensor(scores, dtype=torch.float32)
    
    # Apply NMS
    keep_indices = nms(boxes, scores, iou_threshold)
    
    return keep_indices.numpy()

def optimize_threshold(predictions, ground_truth, metric='f1'):
    """
    Find optimal confidence threshold
    
    Args:
        predictions: Array of prediction confidences
        ground_truth: Array of ground truth labels
        metric: Metric to optimize ('f1', 'accuracy', 'recall', 'precision')
        
    Returns:
        optimal_threshold, best_score
    """
    from sklearn.metrics import f1_score, accuracy_score, recall_score, precision_score
    
    thresholds = np.arange(0.1, 1.0, 0.05)
    best_score = 0
    optimal_threshold = 0.5
    
    for threshold in thresholds:
        pred_labels = (predictions >= threshold).astype(int)
        
        if metric == 'f1':
            score = f1_score(ground_truth, pred_labels, average='weighted')
        elif metric == 'accuracy':
            score = accuracy_score(ground_truth, pred_labels)
        elif metric == 'recall':
            score = recall_score(ground_truth, pred_labels, average='weighted')
        elif metric == 'precision':
            score = precision_score(ground_truth, pred_labels, average='weighted')
        
        if score > best_score:
            best_score = score
            optimal_threshold = threshold
    
    print(f"Optimal threshold: {optimal_threshold:.2f}")
    print(f"Best {metric}: {best_score:.4f}")
    
    return optimal_threshold, best_score

def refine_bounding_boxes(boxes, image_size=(640, 640), min_box_size=20):
    """
    Refine bounding boxes by removing too small boxes and clipping to image
    
    Args:
        boxes: List of box dictionaries
        image_size: Image dimensions (width, height)
        min_box_size: Minimum box dimension
        
    Returns:
        Refined boxes
    """
    refined_boxes = []
    img_w, img_h = image_size
    
    for box in boxes:
        x, y, w, h = box['x'], box['y'], box['width'], box['height']
        
        # Clip to image boundaries
        x = max(0, min(x, img_w))
        y = max(0, min(y, img_h))
        w = min(w, img_w - x)
        h = min(h, img_h - y)
        
        # Filter small boxes
        if w >= min_box_size and h >= min_box_size:
            box_refined = box.copy()
            box_refined.update({'x': x, 'y': y, 'width': w, 'height': h})
            refined_boxes.append(box_refined)
    
    return refined_boxes