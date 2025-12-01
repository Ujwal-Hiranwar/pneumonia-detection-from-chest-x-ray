import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class MetricsCalculator:
    """
    Calculate and visualize classification metrics
    """
    def __init__(self, num_classes=2, class_names=None):
        """
        Args:
            num_classes: Number of classes
            class_names: List of class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f'Class {i}' for i in range(num_classes)]
        
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.all_preds = []
        self.all_labels = []
        self.all_probs = []
    
    def update(self, preds, labels, probs=None):
        """
        Update metrics with new batch
        
        Args:
            preds: Predicted labels
            labels: True labels
            probs: Prediction probabilities (optional)
        """
        self.all_preds.extend(preds.cpu().numpy() if torch.is_tensor(preds) else preds)
        self.all_labels.extend(labels.cpu().numpy() if torch.is_tensor(labels) else labels)
        
        if probs is not None:
            self.all_probs.extend(probs.cpu().numpy() if torch.is_tensor(probs) else probs)
    
    def compute(self):
        """Compute all metrics"""
        preds = np.array(self.all_preds)
        labels = np.array(self.all_labels)
        
        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'precision': precision_score(labels, preds, average='weighted', zero_division=0),
            'recall': recall_score(labels, preds, average='weighted', zero_division=0),
            'f1': f1_score(labels, preds, average='weighted', zero_division=0),
        }
        
        # ROC-AUC (if probabilities available)
        if len(self.all_probs) > 0:
            probs = np.array(self.all_probs)
            if self.num_classes == 2:
                metrics['roc_auc'] = roc_auc_score(labels, probs[:, 1])
            else:
                metrics['roc_auc'] = roc_auc_score(labels, probs, multi_class='ovr')
        
        # Per-class metrics
        metrics['per_class_precision'] = precision_score(labels, preds, average=None, zero_division=0)
        metrics['per_class_recall'] = recall_score(labels, preds, average=None, zero_division=0)
        metrics['per_class_f1'] = f1_score(labels, preds, average=None, zero_division=0)
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(labels, preds)
        
        return metrics
    
    def print_metrics(self, metrics):
        """Print metrics in formatted way"""
        print("\n" + "=" * 60)
        print("EVALUATION METRICS")
        print("=" * 60)
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1']:.4f}")
        
        if 'roc_auc' in metrics:
            print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        print("\nPer-Class Metrics:")
        print("-" * 60)
        for i, class_name in enumerate(self.class_names):
            print(f"{class_name}:")
            print(f"  Precision: {metrics['per_class_precision'][i]:.4f}")
            print(f"  Recall:    {metrics['per_class_recall'][i]:.4f}")
            print(f"  F1-Score:  {metrics['per_class_f1'][i]:.4f}")
        
        print("\nClassification Report:")
        print("-" * 60)
        print(classification_report(
            self.all_labels, 
            self.all_preds, 
            target_names=self.class_names
        ))
    
    def plot_confusion_matrix(self, save_path='outputs/visualizations/confusion_matrix.png'):
        """Plot confusion matrix"""
        metrics = self.compute()
        cm = metrics['confusion_matrix']
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
        plt.close()
    
    def plot_roc_curve(self, save_path='outputs/visualizations/roc_curve.png'):
        """Plot ROC curve"""
        if len(self.all_probs) == 0:
            print("No probabilities available for ROC curve")
            return
        
        from sklearn.metrics import roc_curve, auc
        
        labels = np.array(self.all_labels)
        probs = np.array(self.all_probs)
        
        plt.figure(figsize=(10, 8))
        
        if self.num_classes == 2:
            fpr, tpr, _ = roc_curve(labels, probs[:, 1])
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.2f})')
        else:
            for i in range(self.num_classes):
                fpr, tpr, _ = roc_curve(labels == i, probs[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, 
                        label=f'{self.class_names[i]} (AUC = {roc_auc:.2f})')
        
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ROC curve saved to: {save_path}")
        plt.close()


def calculate_map(pred_boxes, true_boxes, iou_threshold=0.5):
    """
    Calculate mAP for object detection
    
    Args:
        pred_boxes: List of predicted boxes per image
        true_boxes: List of true boxes per image
        iou_threshold: IoU threshold for matching
    
    Returns:
        mAP score
    """
    from torchvision.ops import box_iou
    
    aps = []
    
    for pred, true in zip(pred_boxes, true_boxes):
        if len(true) == 0:
            continue
        
        if len(pred) == 0:
            aps.append(0.0)
            continue
        
        # Calculate IoU matrix
        ious = box_iou(
            torch.tensor(pred[:, :4]), 
            torch.tensor(true[:, :4])
        )
        
        # Match predictions to ground truth
        max_ious, matches = ious.max(dim=1)
        
        # Calculate precision and recall
        tp = (max_ious >= iou_threshold).sum().item()
        fp = (max_ious < iou_threshold).sum().item()
        fn = len(true) - tp
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # Average precision
        ap = precision * recall if recall > 0 else 0
        aps.append(ap)
    
    mAP = np.mean(aps) if aps else 0.0
    return mAP
