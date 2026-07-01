#!/usr/bin/env python3
"""
fusion_automatic_threshold_assessment_probabilityAveraging_perclass.py

Combines the text-based (ClinicalBERT) and image-based (MobileNetV3)
pathophysiology classifiers for a single venous territory via late fusion
(probability averaging), then performs per-class decision-threshold
optimisation on the fused probabilities.

Several fusion strategies (probability averaging, weighted averaging,
confidence-weighted averaging) are evaluated for comparison, but probability
averaging is fixed as the method used for threshold optimisation, consistent
with the thesis methodology. Detailed per-class metrics (precision, recall,
F1, AUC) are produced for every model at every fusion stage.

The territory is set via the VESSEL environment variable (default "SSV");
the same script was reused for each of the four venous territories (GSV,
SSV, Deep, Perf) by changing this one setting.

Inputs:  pickled fusion_data_{train,test}.pkl files produced by the text and
         image grid search / training scripts for this territory (set via
         TEXT_RESULTS_DIR / IMAGE_RESULTS_DIR environment variables)
         PROJECT_ROOT/Data/anatomical_train.csv, anatomical_test.csv
Outputs: fusion method comparison, threshold-optimisation results, per-class
         metrics, and summary plots/report
"""

import os
import sys
import datetime
import numpy as np
import pandas as pd
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_auc_score, roc_curve, auc, accuracy_score, f1_score, balanced_accuracy_score,
    precision_score, recall_score
)
from sklearn.preprocessing import label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from tqdm import tqdm
import shutil

# -----------------------------
# Project root (set via environment variable, defaults to current directory)
# -----------------------------
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", ".")


# =============================================================================
# CONFIGURATION
# =============================================================================

# Pathology type
PATHOLOGY_TYPE = os.environ.get("VESSEL", "SSV")  # GSV / SSV / Deep / Perf

# FIXED: Always use Probability Averaging for threshold optimization
SELECTED_FUSION_METHOD = "Probability Averaging"

# Metric for comparison purposes (not for selection)
COMPARISON_METRIC = "f1_macro"  # Options: "auc_macro", "auc_micro", "f1_macro", "balanced_accuracy"

# Paths to your model results (update if your output directories differ)
project_root = PROJECT_ROOT

# Individual model result directories
# Set these to the output directories produced by the corresponding
# text- and image-based grid search / training scripts for this pathology
# (e.g. "text_pathoanatomical_fusion_{VESSEL}_..._<timestamp>").
text_results_dir = os.environ.get(
    "TEXT_RESULTS_DIR",
    os.path.join(project_root, "Results", f"text_pathoanatomical_fusion_{PATHOLOGY_TYPE}_grouped_macroAUC_optimised")
)
image_results_dir = os.environ.get(
    "IMAGE_RESULTS_DIR",
    os.path.join(project_root, "Results", f"diagram_pathoanatomical_fusion_{PATHOLOGY_TYPE}_grouped_macroAUC_optimised")
)

# Class structure configuration (4-class system) — shared across all territories
CLASS_NAMES = ["Reflux", "Obstructive", "Normal", "Unable to classify"]
GROUPED_CLASSES = True  # Set to True if using grouped classes (e.g., O and B combined)
COMBINE_CLASSES = {'O': 'Obstructive', 'B': 'Obstructive'}  # Classes to combine
RENAME_CLASSES = {'R': 'Reflux', 'S': 'Normal'}  # Classes to rename

CONFUSION_MATRIX_ORDER = ["Obstructive", "Reflux", "Normal", "Unable to classify"]

# Output directory for fusion results
script_name = f"{PATHOLOGY_TYPE.lower()}_fusion_prob_avg_optimized"
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
fusion_results_dir = os.path.join(project_root, "Results", f"{script_name}_{timestamp}")
os.makedirs(fusion_results_dir, exist_ok=True)

# Create organized subdirectories
fusion_methods_dir = os.path.join(fusion_results_dir, "01_fusion_methods_evaluation")
prob_avg_optimization_dir = os.path.join(fusion_results_dir, "02_probability_averaging_threshold_optimization")
summary_dir = os.path.join(fusion_results_dir, "00_summary")
per_class_dir = os.path.join(fusion_results_dir, "03_per_class_metrics")

os.makedirs(fusion_methods_dir, exist_ok=True)
os.makedirs(prob_avg_optimization_dir, exist_ok=True)
os.makedirs(summary_dir, exist_ok=True)
os.makedirs(per_class_dir, exist_ok=True)

print(f"{PATHOLOGY_TYPE} Fusion results will be saved to: {fusion_results_dir}")
print(f"  - Fusion methods evaluation: {fusion_methods_dir}")
print(f"  - Probability Averaging threshold optimization: {prob_avg_optimization_dir}")
print(f"  - Summary: {summary_dir}")
print(f"  - Per-class metrics: {per_class_dir}")
print(f"  - Selected fusion method: {SELECTED_FUSION_METHOD} (FIXED)")
print(f"  - Comparison metric: {COMPARISON_METRIC}")

# Random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# =============================================================================
# DATA LOADING FUNCTIONS
# =============================================================================

def replicate_model_splits():
    """
    Replicate the exact same data splits used by the individual text and image models.
    """
    print(f"\n=== REPLICATING {PATHOLOGY_TYPE} MODEL DATA SPLITS ===")
    
    # Load the original training CSV
    train_csv = os.path.join(project_root, "Data", "anatomical_train.csv")
    df = pd.read_csv(train_csv)
    
    # Uses the "{VESSEL} path (diagram)" column for images and "{VESSEL} path"
    # for text; we use the diagram column for consistency
    pathology_column = f"{PATHOLOGY_TYPE} path (diagram)"
    
    # Apply preprocessing
    df[pathology_column] = df[pathology_column].fillna("Unable to classify")
    
    # Apply class combinations if configured
    if GROUPED_CLASSES and COMBINE_CLASSES:
        for old_class, new_class in COMBINE_CLASSES.items():
            df[pathology_column] = df[pathology_column].replace(old_class, new_class)
    
    # Apply class renamings if configured
    if RENAME_CLASSES:
        for old_name, new_name in RENAME_CLASSES.items():
            df[pathology_column] = df[pathology_column].replace(old_name, new_name)
    
    # Create label mapping
    label_map = {class_name: idx for idx, class_name in enumerate(CLASS_NAMES)}
    
    df['label'] = df[pathology_column].map(label_map)
    
    # Remove any unmapped labels
    df = df.dropna(subset=['label']).copy()
    df['label'] = df['label'].astype(int)
    
    # Replicate the 80:20 split with same seed as individual models
    train_df, val_df = train_test_split(
        df, 
        test_size=0.2, 
        stratify=df['label'], 
        random_state=42
    )
    
    print(f"Original {PATHOLOGY_TYPE} training data: {len(df)} samples")
    print(f"After 80:20 split:")
    print(f"  - Training (for fusion): {len(train_df)} samples")
    print(f"  - Validation (for threshold tuning): {len(val_df)} samples")
    
    # Print class distribution for imbalance assessment
    print(f"\nClass distribution in training data:")
    for class_name, class_id in label_map.items():
        count = np.sum(train_df['label'] == class_id)
        percentage = (count / len(train_df)) * 100
        print(f"  - {class_name}: {count} ({percentage:.1f}%)")
    
    # Create ground truth from both splits
    train_fusion_ground_truth = train_df['label'].values
    val_fusion_ground_truth = val_df['label'].values
    
    print(f"{PATHOLOGY_TYPE} Train fusion ground truth shape: {train_fusion_ground_truth.shape}")
    print(f"{PATHOLOGY_TYPE} Validation fusion ground truth shape: {val_fusion_ground_truth.shape}")
    
    return train_fusion_ground_truth, val_fusion_ground_truth, label_map

def load_test_fusion_ground_truth():
    """Load test fusion ground truth for the configured pathology territory."""
    print(f"\n=== LOADING {PATHOLOGY_TYPE} TEST FUSION GROUND TRUTH ===")
    
    test_csv_path = os.path.join(project_root, "Data", "anatomical_test.csv")
    test_df = pd.read_csv(test_csv_path)
    
    # Get the appropriate column name
    pathology_column = f"{PATHOLOGY_TYPE} path (diagram)"
    
    # Apply same preprocessing
    test_df[pathology_column] = test_df[pathology_column].fillna("Unable to classify")
    
    # Apply class combinations if configured
    if GROUPED_CLASSES and COMBINE_CLASSES:
        for old_class, new_class in COMBINE_CLASSES.items():
            test_df[pathology_column] = test_df[pathology_column].replace(old_class, new_class)
    
    # Apply class renamings if configured
    if RENAME_CLASSES:
        for old_name, new_name in RENAME_CLASSES.items():
            test_df[pathology_column] = test_df[pathology_column].replace(old_name, new_name)
    
    # Create label mapping
    label_map = {class_name: idx for idx, class_name in enumerate(CLASS_NAMES)}
    test_df['label'] = test_df[pathology_column].map(label_map)
    
    # Remove any unmapped labels
    test_df = test_df.dropna(subset=['label']).copy()
    test_df['label'] = test_df['label'].astype(int)
    
    test_fusion_ground_truth = test_df['label'].values
    
    print(f"{PATHOLOGY_TYPE} Test fusion ground truth shape: {test_fusion_ground_truth.shape}")
    
    # Print test class distribution
    print(f"\nClass distribution in test data:")
    for class_name, class_id in label_map.items():
        count = np.sum(test_fusion_ground_truth == class_id)
        percentage = (count / len(test_fusion_ground_truth)) * 100
        print(f"  - {class_name}: {count} ({percentage:.1f}%)")
    
    return test_fusion_ground_truth

def load_fusion_data(results_dir, data_filename):
    """Load the logit and probability data saved from individual model runs."""
    data_path = os.path.join(results_dir, data_filename)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Fusion data not found: {data_path}")
    
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    return data

# =============================================================================
# FUSION METHODS
# =============================================================================

def confidence_weighted_fusion(text_probs, image_probs):
    """Weight each model's contribution based on prediction confidence."""
    # Calculate confidence as max probability for each prediction
    text_confidence = np.max(text_probs, axis=1)
    image_confidence = np.max(image_probs, axis=1)
    
    # Normalize confidences to sum to 1 for each sample
    total_confidence = text_confidence + image_confidence
    text_weights = text_confidence / total_confidence
    image_weights = image_confidence / total_confidence
    
    # Apply sample-wise weighting
    fused_probs = (text_weights[:, np.newaxis] * text_probs + 
                   image_weights[:, np.newaxis] * image_probs)
    fused_preds = np.argmax(fused_probs, axis=1)
    
    return fused_preds, fused_probs

def probability_averaging_fusion(text_probs, image_probs):
    """Simple average of probabilities."""
    fused_probs = (text_probs + image_probs) / 2
    fused_preds = np.argmax(fused_probs, axis=1)
    return fused_preds, fused_probs

def weighted_averaging_fusion(text_probs, image_probs, text_weight=0.6):
    """Weighted average of probabilities."""
    fused_probs = (text_weight * text_probs) + ((1-text_weight) * image_probs)
    fused_preds = np.argmax(fused_probs, axis=1)
    return fused_preds, fused_probs

# =============================================================================
# ENHANCED EVALUATION FUNCTIONS WITH PER-CLASS METRICS
# =============================================================================

def calculate_per_class_metrics(predictions, probabilities, true_labels, model_name, label_map):
    """Calculate detailed per-class metrics."""
    # Convert to original label format
    inv_label_map = {v: k for k, v in label_map.items()}
    pred_labels = [inv_label_map[i] for i in predictions]
    true_labels_str = [inv_label_map[i] for i in true_labels]
    
    # Get classification report as dict
    report_dict = classification_report(true_labels_str, pred_labels, 
                                      labels=CLASS_NAMES, output_dict=True, zero_division=0)
    
    # Calculate per-class AUC if probabilities available
    per_class_auc = {}
    if probabilities is not None:
        n_classes = len(CLASS_NAMES)
        true_labels_binarized = label_binarize(true_labels, classes=range(n_classes))
        
        for i, class_name in enumerate(CLASS_NAMES):
            try:
                if len(np.unique(true_labels_binarized[:, i])) > 1:  # Check if both classes present
                    auc_score = roc_auc_score(true_labels_binarized[:, i], probabilities[:, i])
                    per_class_auc[class_name] = auc_score
                else:
                    per_class_auc[class_name] = None
            except:
                per_class_auc[class_name] = None
    
    # Organize per-class metrics
    per_class_metrics = []
    for class_name in CLASS_NAMES:
        if class_name in report_dict:
            class_metrics = {
                'model_name': model_name,
                'class_name': class_name,
                'precision': report_dict[class_name]['precision'],
                'recall': report_dict[class_name]['recall'],
                'f1_score': report_dict[class_name]['f1-score'],
                'support': report_dict[class_name]['support'],
                'auc': per_class_auc.get(class_name, None) if probabilities is not None else None
            }
        else:
            class_metrics = {
                'model_name': model_name,
                'class_name': class_name,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'support': 0,
                'auc': None
            }
        per_class_metrics.append(class_metrics)
    
    return per_class_metrics

def plot_roc_curves(true_labels, probabilities, model_name, output_dir):
    """Plot and save ROC curves for multi-class classification."""
    n_classes = probabilities.shape[1]
    
    # Binarize the labels for ROC calculation
    true_labels_binarized = label_binarize(true_labels, classes=range(n_classes))
    
    # Compute ROC curve and AUC for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(true_labels_binarized[:, i], probabilities[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Compute micro-average ROC curve and AUC
    fpr["micro"], tpr["micro"], _ = roc_curve(true_labels_binarized.ravel(), probabilities.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    
    # Compute macro-average ROC curve and AUC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
    
    # Plot all ROC curves
    plt.figure(figsize=(10, 8))
    
    # Plot micro-average
    plt.plot(fpr["micro"], tpr["micro"],
             label=f'Micro-average (AUC = {roc_auc["micro"]:.3f})',
             color='deeppink', linestyle=':', linewidth=3)
    
    # Plot macro-average
    plt.plot(fpr["macro"], tpr["macro"],
             label=f'Macro-average (AUC = {roc_auc["macro"]:.3f})',
             color='navy', linestyle=':', linewidth=3)
    
    # Plot ROC curves for each class
    colors = plt.cm.Set1(np.linspace(0, 1, n_classes))
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{CLASS_NAMES[i]} (AUC = {roc_auc[i]:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random (AUC = 0.500)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves - {model_name}')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curves.png"), dpi=300)
    plt.close()
    
    return roc_auc["macro"], roc_auc["micro"]

def evaluate_model_comprehensive(predictions, probabilities, true_labels, model_name, 
                               output_dir, label_map, save_confusion_matrix=True, save_roc=True):
    """Comprehensive evaluation of a model's performance including AUC metrics and per-class breakdown."""
    
    # Convert to original label format
    inv_label_map = {v: k for k, v in label_map.items()}
    pred_labels = [inv_label_map[i] for i in predictions]
    true_labels_str = [inv_label_map[i] for i in true_labels]
    
    # Create model directory
    safe_model_name = model_name.replace(' ', '_').replace('(', '').replace(')', '').replace('%', 'pct').lower()
    model_dir = os.path.join(output_dir, safe_model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    # Classification Report
    report_dict = classification_report(true_labels_str, pred_labels, 
                                      labels=CLASS_NAMES, output_dict=True, zero_division=0)
    report_str = classification_report(true_labels_str, pred_labels, 
                                     labels=CLASS_NAMES, zero_division=0)
    
    # Save reports
    with open(os.path.join(model_dir, "classification_report.txt"), "w") as f:
        f.write(f"Model: {model_name}\n")
        f.write("="*60 + "\n\n")
        f.write(report_str)
    
    # Calculate per-class metrics
    per_class_metrics = calculate_per_class_metrics(predictions, probabilities, true_labels, model_name, label_map)
    
    # Save per-class metrics to CSV
    per_class_df = pd.DataFrame(per_class_metrics)
    per_class_df.to_csv(os.path.join(model_dir, "per_class_metrics.csv"), index=False)
    
    # Calculate AUC metrics and save ROC curves
    if save_roc and probabilities is not None:
        auc_macro, auc_micro = plot_roc_curves(true_labels, probabilities, model_name, model_dir)
    else:
        auc_macro, auc_micro = None, None
    
    # Save confusion matrix if requested
    if save_confusion_matrix:
        cm = confusion_matrix(true_labels_str, pred_labels, labels=CONFUSION_MATRIX_ORDER)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                    xticklabels=CONFUSION_MATRIX_ORDER, yticklabels=CONFUSION_MATRIX_ORDER)
        plt.ylabel("True")
        plt.xlabel("Predicted")
        plt.title(f"{model_name}")
        plt.tight_layout()
        plt.savefig(os.path.join(model_dir, "confusion_matrix.png"), dpi=300)
        plt.close()
    
    # Calculate metrics
    balanced_acc = balanced_accuracy_score(true_labels, predictions)
    
    return {
        'model_name': model_name,
        'accuracy': report_dict.get('accuracy', 0),
        'balanced_accuracy': balanced_acc,
        'f1_macro': report_dict.get('macro avg', {}).get('f1-score', 0),
        'f1_weighted': report_dict.get('weighted avg', {}).get('f1-score', 0),
        'auc_macro': auc_macro,
        'auc_micro': auc_micro,
        'per_class_metrics': per_class_metrics
    }

# =============================================================================
# PER-CLASS ANALYSIS FUNCTIONS
# =============================================================================

def create_per_class_comparison_plots(all_per_class_metrics, output_dir):
    """Create comprehensive per-class comparison visualizations."""
    
    # Combine all per-class metrics
    all_metrics_df = pd.DataFrame([metric for metrics_list in all_per_class_metrics for metric in metrics_list])
    
    # Create per-class metric comparison plots
    metrics_to_plot = ['precision', 'recall', 'f1_score', 'auc']
    
    for metric in metrics_to_plot:
        if metric == 'auc':
            # Filter out None values for AUC
            metric_df = all_metrics_df[all_metrics_df[metric].notna()]
            if metric_df.empty:
                continue
        else:
            metric_df = all_metrics_df
        
        plt.figure(figsize=(14, 8))
        
        # Create pivot table for heatmap
        pivot_df = metric_df.pivot(index='model_name', columns='class_name', values=metric)
        
        # Create heatmap
        sns.heatmap(pivot_df, annot=True, fmt='.3f', cmap='YlOrRd', 
                   cbar_kws={'label': metric.title()})
        plt.title(f'Per-Class {metric.title()} Comparison')
        plt.xlabel('Class')
        plt.ylabel('Model')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"per_class_{metric}_comparison.png"), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create bar plot for each class
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for i, class_name in enumerate(CLASS_NAMES):
            if i < len(axes):
                ax = axes[i]
                class_data = metric_df[metric_df['class_name'] == class_name]
                
                if not class_data.empty:
                    bars = ax.bar(range(len(class_data)), class_data[metric])
                    ax.set_title(f'{class_name} - {metric.title()}')
                    ax.set_ylabel(metric.title())
                    ax.set_xticks(range(len(class_data)))
                    ax.set_xticklabels(class_data['model_name'], rotation=45, ha='right')
                    ax.grid(True, alpha=0.3)
                    
                    # Highlight best performing model
                    if len(class_data) > 0:
                        best_idx = class_data[metric].idxmax()
                        best_pos = class_data.index.get_loc(best_idx)
                        bars[best_pos].set_color('red')
                        bars[best_pos].set_alpha(0.8)
                    
                    # Add value labels on bars
                    for j, value in enumerate(class_data[metric]):
                        ax.text(j, value + 0.01, f'{value:.3f}', ha='center', va='bottom', fontsize=8)
        
        # Hide empty subplots
        for i in range(len(CLASS_NAMES), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(f'Per-Class {metric.title()} by Model', fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"per_class_{metric}_by_model.png"), 
                   dpi=300, bbox_inches='tight')
        plt.close()

def save_consolidated_per_class_metrics(all_per_class_metrics, output_dir):
    """Save consolidated per-class metrics across all models."""
    
    # Combine all metrics
    all_metrics_df = pd.DataFrame([metric for metrics_list in all_per_class_metrics for metric in metrics_list])
    
    # Save comprehensive CSV
    all_metrics_df.to_csv(os.path.join(output_dir, "all_models_per_class_metrics.csv"), index=False)
    
    # Create summary statistics
    summary_stats = []
    
    for class_name in CLASS_NAMES:
        class_data = all_metrics_df[all_metrics_df['class_name'] == class_name]
        
        for metric in ['precision', 'recall', 'f1_score', 'auc']:
            if metric == 'auc':
                metric_data = class_data[class_data[metric].notna()][metric]
            else:
                metric_data = class_data[metric]
            
            if not metric_data.empty:
                summary_stats.append({
                    'class_name': class_name,
                    'metric': metric,
                    'mean': metric_data.mean(),
                    'std': metric_data.std(),
                    'min': metric_data.min(),
                    'max': metric_data.max(),
                    'best_model': class_data.loc[metric_data.idxmax(), 'model_name'] if len(metric_data) > 0 else None
                })
    
    summary_df = pd.DataFrame(summary_stats)
    summary_df.to_csv(os.path.join(output_dir, "per_class_summary_statistics.csv"), index=False)
    
    # Create per-class ranking
    rankings = []
    for class_name in CLASS_NAMES:
        class_data = all_metrics_df[all_metrics_df['class_name'] == class_name]
        class_ranked = class_data.sort_values('f1_score', ascending=False).reset_index(drop=True)
        class_ranked['rank'] = range(1, len(class_ranked) + 1)
        rankings.append(class_ranked[['model_name', 'class_name', 'f1_score', 'rank']])
    
    if rankings:
        rankings_df = pd.concat(rankings, ignore_index=True)
        rankings_df.to_csv(os.path.join(output_dir, "per_class_f1_rankings.csv"), index=False)

# =============================================================================
# MAIN ANALYSIS FUNCTIONS
# =============================================================================

def evaluate_fusion_methods_for_comparison():
    """Evaluate all fusion methods for comparison, but always select Probability Averaging."""
    print("\n" + "="*80)
    print(f"PHASE 1: EVALUATING FUSION METHODS FOR COMPARISON - {PATHOLOGY_TYPE}")
    print(f"Fixed selection: {SELECTED_FUSION_METHOD}")
    print(f"Comparison metric: {COMPARISON_METRIC}")
    print("="*80)
    
    results = []
    all_per_class_metrics = []
    fusion_methods_data = {}  # Store the actual predictions and probabilities
    
    # Extract test data
    text_test_probs = text_test_data['probabilities']
    image_test_probs = image_test_data['probabilities']
    text_test_preds = np.argmax(text_test_probs, axis=1)
    image_test_preds = np.argmax(image_test_probs, axis=1)
    
    # 1. Individual Models
    print("\nEvaluating individual models...")
    
    # Text Model
    result = evaluate_model_comprehensive(text_test_preds, text_test_probs, test_fusion_ground_truth, 
                                       "Text Model (Individual)", fusion_methods_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    fusion_methods_data["Text Model (Individual)"] = {
        'predictions': text_test_preds,
        'probabilities': text_test_probs
    }
    
    # Image Model
    result = evaluate_model_comprehensive(image_test_preds, image_test_probs, test_fusion_ground_truth, 
                                       "Image Model (Individual)", fusion_methods_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    fusion_methods_data["Image Model (Individual)"] = {
        'predictions': image_test_preds,
        'probabilities': image_test_probs
    }
    
    # 2. Simple Fusion Methods
    print("\nEvaluating fusion methods...")
    
    # Probability Averaging (SELECTED METHOD)
    prob_avg_preds, prob_avg_probs = probability_averaging_fusion(text_test_probs, image_test_probs)
    result = evaluate_model_comprehensive(prob_avg_preds, prob_avg_probs, test_fusion_ground_truth, 
                                       "Probability Averaging", fusion_methods_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    fusion_methods_data["Probability Averaging"] = {
        'predictions': prob_avg_preds,
        'probabilities': prob_avg_probs
    }
    
    # Weighted Averaging
    weighted_preds, weighted_probs = weighted_averaging_fusion(text_test_probs, image_test_probs, 0.6)
    result = evaluate_model_comprehensive(weighted_preds, weighted_probs, test_fusion_ground_truth, 
                                       "Weighted Averaging (60% Text)", fusion_methods_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    fusion_methods_data["Weighted Averaging (60% Text)"] = {
        'predictions': weighted_preds,
        'probabilities': weighted_probs
    }
    
    # Confidence Weighted
    conf_preds, conf_probs = confidence_weighted_fusion(text_test_probs, image_test_probs)
    result = evaluate_model_comprehensive(conf_preds, conf_probs, test_fusion_ground_truth, 
                                       "Confidence Weighted", fusion_methods_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    fusion_methods_data["Confidence Weighted"] = {
        'predictions': conf_preds,
        'probabilities': conf_probs
    }
    
    # Logit Concatenation (if available)
    if 'logits' in text_train_data and 'logits' in image_train_data:
        print("\nEvaluating logit concatenation...")
        text_train_logits = text_train_data['logits']
        text_test_logits = text_test_data['logits']
        image_train_logits = image_train_data['logits']
        image_test_logits = image_test_data['logits']
        
        train_concatenated = np.concatenate([text_train_logits, image_train_logits], axis=1)
        test_concatenated = np.concatenate([text_test_logits, image_test_logits], axis=1)
        
        X_train, X_val, y_train, y_val = train_test_split(
            train_concatenated, train_fusion_ground_truth,
            test_size=0.2, stratify=train_fusion_ground_truth, random_state=RANDOM_SEED
        )
        
        lr_classifier = LogisticRegression(
            random_state=RANDOM_SEED, max_iter=1000, C=0.5, penalty='l2'
        )
        lr_classifier.fit(X_train, y_train)
        
        lr_preds = lr_classifier.predict(test_concatenated)
        lr_probs = lr_classifier.predict_proba(test_concatenated)
        
        result = evaluate_model_comprehensive(lr_preds, lr_probs, test_fusion_ground_truth, 
                                           "Logit Concatenation", fusion_methods_dir, label_map)
        results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
        all_per_class_metrics.append(result['per_class_metrics'])
        fusion_methods_data["Logit Concatenation"] = {
            'predictions': lr_preds,
            'probabilities': lr_probs
        }
    
    # Save fusion methods comparison
    fusion_df = pd.DataFrame(results).round(4)
    fusion_df.to_csv(os.path.join(fusion_methods_dir, "fusion_methods_comparison.csv"), index=False)
    
    # Save and visualize per-class metrics for fusion methods
    fusion_per_class_dir = os.path.join(per_class_dir, "01_fusion_methods")
    os.makedirs(fusion_per_class_dir, exist_ok=True)
    
    save_consolidated_per_class_metrics(all_per_class_metrics, fusion_per_class_dir)
    create_per_class_comparison_plots(all_per_class_metrics, fusion_per_class_dir)
    
    # Create visualization with Probability Averaging highlighted
    create_comparison_plot_with_selection(fusion_df, fusion_methods_dir, f"Fusion Methods Comparison - {PATHOLOGY_TYPE}")
    
    # Always return Probability Averaging data
    print(f"\n=== SELECTED FUSION METHOD (FIXED): {SELECTED_FUSION_METHOD} ===")
    selected_method_data = fusion_methods_data[SELECTED_FUSION_METHOD]
    selected_method_result = next(r for r in results if r['model_name'] == SELECTED_FUSION_METHOD)
    
    print(f"   📊 {COMPARISON_METRIC.upper()}: {selected_method_result[COMPARISON_METRIC]:.4f}")
    print(f"   📊 F1-Macro: {selected_method_result['f1_macro']:.4f}")
    print(f"   📊 Balanced Accuracy: {selected_method_result['balanced_accuracy']:.4f}")
    if selected_method_result['auc_macro'] is not None:
        print(f"   📊 AUC-Macro: {selected_method_result['auc_macro']:.4f}")
    
    return fusion_df, SELECTED_FUSION_METHOD, selected_method_data

def evaluate_threshold_strategies_for_probability_averaging(prob_avg_data):
    """Evaluate threshold optimization strategies for Probability Averaging."""
    print("\n" + "="*80)
    print(f"PHASE 2: THRESHOLD OPTIMIZATION FOR PROBABILITY AVERAGING")
    print("="*80)
    
    # Get validation data for Probability Averaging
    text_train_probs = text_train_data['probabilities']
    image_train_probs = image_train_data['probabilities']
    
    # Split for validation
    train_indices = np.arange(len(text_train_probs))
    train_idx, val_idx = train_test_split(
        train_indices, test_size=0.2, stratify=train_fusion_ground_truth, random_state=42
    )
    
    text_val_probs = text_train_probs[val_idx]
    image_val_probs = image_train_probs[val_idx]
    val_labels = train_fusion_ground_truth[val_idx]
    
    # Generate validation probabilities for Probability Averaging
    _, val_probs = probability_averaging_fusion(text_val_probs, image_val_probs)
    
    # Get test probabilities
    test_probs = prob_avg_data['probabilities']
    
    results = []
    all_per_class_metrics = []
    threshold_info = {}
    
    # 0. Baseline (No Threshold Optimization)
    baseline_preds = np.argmax(test_probs, axis=1)
    result = evaluate_model_comprehensive(baseline_preds, test_probs, test_fusion_ground_truth, 
                                       f"Probability Averaging - No Threshold Optimization (Baseline)", 
                                       prob_avg_optimization_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    
    # 1. Basic Threshold Tuning
    print("\n1. Basic Threshold Tuning...")
    basic_thresholds, _ = optimize_ovr_thresholds(val_probs, val_labels, threshold_range=(0.05, 0.95))
    basic_preds = apply_ovr_thresholds(test_probs, basic_thresholds)
    result = evaluate_model_comprehensive(basic_preds, test_probs, test_fusion_ground_truth, 
                                       f"Probability Averaging - Basic Threshold Tuning", 
                                       prob_avg_optimization_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    threshold_info['basic'] = basic_thresholds
    
    # 2. Margin-Aware
    print("\n2. Margin-Aware Thresholds...")
    margin_preds = apply_ovr_thresholds_improved(test_probs, basic_thresholds, strategy='margin_aware')
    result = evaluate_model_comprehensive(margin_preds, test_probs, test_fusion_ground_truth, 
                                       f"Probability Averaging - Margin-Aware Thresholds", 
                                       prob_avg_optimization_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    
    # 3. Ratio-Aware
    print("\n3. Ratio-Aware Thresholds...")
    ratio_preds = apply_ovr_thresholds_improved(test_probs, basic_thresholds, strategy='ratio_aware')
    result = evaluate_model_comprehensive(ratio_preds, test_probs, test_fusion_ground_truth, 
                                       f"Probability Averaging - Ratio-Aware Thresholds", 
                                       prob_avg_optimization_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    
    # 4. Relative Thresholds
    print("\n4. Relative (Percentile) Thresholds...")
    relative_thresholds = optimize_relative_thresholds(val_probs, val_labels)
    relative_preds = apply_ovr_thresholds_improved(test_probs, relative_thresholds, strategy='margin_aware')
    result = evaluate_model_comprehensive(relative_preds, test_probs, test_fusion_ground_truth, 
                                       f"Probability Averaging - Relative Thresholds", 
                                       prob_avg_optimization_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    threshold_info['relative'] = relative_thresholds
    
    # 5. Cost-Sensitive Thresholds
    print("\n5. Cost-Sensitive Thresholds...")
    cost_thresholds = optimize_cost_sensitive_thresholds(val_probs, val_labels)
    cost_preds = apply_ovr_thresholds_improved(test_probs, cost_thresholds, strategy='margin_aware')
    result = evaluate_model_comprehensive(cost_preds, test_probs, test_fusion_ground_truth, 
                                       f"Probability Averaging - Cost-Sensitive Thresholds", 
                                       prob_avg_optimization_dir, label_map)
    results.append({k: v for k, v in result.items() if k != 'per_class_metrics'})
    all_per_class_metrics.append(result['per_class_metrics'])
    threshold_info['cost_sensitive'] = cost_thresholds
    
    # Save threshold optimization comparison
    threshold_df = pd.DataFrame(results).round(4)
    threshold_df.to_csv(os.path.join(prob_avg_optimization_dir, "threshold_strategies_comparison.csv"), index=False)
    
    # Save and visualize per-class metrics for threshold strategies
    threshold_per_class_dir = os.path.join(per_class_dir, "02_threshold_optimization")
    os.makedirs(threshold_per_class_dir, exist_ok=True)
    
    save_consolidated_per_class_metrics(all_per_class_metrics, threshold_per_class_dir)
    create_per_class_comparison_plots(all_per_class_metrics, threshold_per_class_dir)
    
    # Save threshold values
    with open(os.path.join(prob_avg_optimization_dir, "threshold_values.json"), "w") as f:
        json.dump(threshold_info, f, indent=4, default=str)
    
    # Create visualization
    create_comparison_plot(threshold_df, prob_avg_optimization_dir, 
                          f"Threshold Optimization - Probability Averaging")
    
    # Create detailed threshold analysis plot
    create_threshold_analysis_plot(threshold_df, prob_avg_optimization_dir, "Probability Averaging")
    
    return threshold_df

# =============================================================================
# THRESHOLD OPTIMIZATION FUNCTIONS
# =============================================================================

def optimize_ovr_thresholds(probabilities, true_labels, metric='f1_macro', 
                           threshold_range=(0.1, 0.9), n_points=81):
    """Optimize threshold for each class independently using One-vs-Rest approach."""
    n_classes = probabilities.shape[1]
    thresholds_to_test = np.linspace(threshold_range[0], threshold_range[1], n_points)
    optimal_thresholds = {}
    threshold_scores = {}
    
    for class_idx in range(n_classes):
        y_binary = (true_labels == class_idx).astype(int)
        class_probs = probabilities[:, class_idx]
        
        best_score = -1
        best_thresh = 0.5
        scores_per_threshold = []
        
        for thresh in tqdm(thresholds_to_test, desc=f"Class {class_idx} ({CLASS_NAMES[class_idx]})", leave=False):
            pred_binary = (class_probs > thresh).astype(int)
            score = f1_score(y_binary, pred_binary, zero_division=0)
            scores_per_threshold.append(score)
            
            if score > best_score:
                best_score = score
                best_thresh = thresh
        
        optimal_thresholds[class_idx] = best_thresh
        threshold_scores[class_idx] = {
            'thresholds': thresholds_to_test.tolist(),
            'scores': scores_per_threshold,
            'best_threshold': best_thresh,
            'best_score': best_score,
            'class_name': CLASS_NAMES[class_idx]
        }
    
    return optimal_thresholds, threshold_scores

def apply_ovr_thresholds(probabilities, optimal_thresholds, strategy='highest_prob'):
    """Apply optimized OvR thresholds to make predictions."""
    n_samples, n_classes = probabilities.shape
    predictions = np.full(n_samples, -1)
    
    for i in range(n_samples):
        sample_probs = probabilities[i]
        
        above_threshold = []
        for class_idx, threshold in optimal_thresholds.items():
            if sample_probs[class_idx] > threshold:
                above_threshold.append(class_idx)
        
        if len(above_threshold) == 1:
            predictions[i] = above_threshold[0]
        elif len(above_threshold) > 1:
            if strategy == 'highest_prob':
                candidates_probs = [sample_probs[idx] for idx in above_threshold]
                best_candidate_idx = above_threshold[np.argmax(candidates_probs)]
                predictions[i] = best_candidate_idx
            else:
                predictions[i] = np.argmax(sample_probs)
        else:
            predictions[i] = np.argmax(sample_probs)
    
    return predictions

def optimize_relative_thresholds(probabilities, true_labels, percentile_range=(10, 90), n_points=81):
    """Optimize thresholds based on percentiles of the probability distribution."""
    n_classes = probabilities.shape[1]
    percentiles_to_test = np.linspace(percentile_range[0], percentile_range[1], n_points)
    optimal_thresholds = {}
    
    for class_idx in range(n_classes):
        class_probs = probabilities[:, class_idx]
        y_binary = (true_labels == class_idx).astype(int)
        
        best_score = -1
        best_thresh = 0.5
        
        for percentile in tqdm(percentiles_to_test, desc=f"Class {class_idx} ({CLASS_NAMES[class_idx]})", leave=False):
            thresh = np.percentile(class_probs, percentile)
            pred_binary = (class_probs > thresh).astype(int)
            score = f1_score(y_binary, pred_binary, zero_division=0)
            
            if score > best_score:
                best_score = score
                best_thresh = thresh
        
        optimal_thresholds[class_idx] = best_thresh
    
    return optimal_thresholds

def optimize_cost_sensitive_thresholds(probabilities, true_labels, class_weights=None):
    """Optimize thresholds considering class importance/costs."""
    if class_weights is None:
        class_counts = np.bincount(true_labels)
        class_weights = 1.0 / (class_counts + 1)
        class_weights = class_weights / class_weights.sum()
    
    n_classes = probabilities.shape[1]
    optimal_thresholds = {}
    
    for class_idx in range(n_classes):
        weight = class_weights[class_idx]
        
        if weight > 0.3:
            threshold_range = (0.2, 0.8)
        else:
            threshold_range = (0.3, 0.9)
        
        thresholds_to_test = np.linspace(threshold_range[0], threshold_range[1], 41)
        
        y_binary = (true_labels == class_idx).astype(int)
        class_probs = probabilities[:, class_idx]
        
        best_score = -1
        best_thresh = 0.5
        
        for thresh in thresholds_to_test:
            pred_binary = (class_probs > thresh).astype(int)
            f1 = f1_score(y_binary, pred_binary, zero_division=0)
            weighted_score = f1 * weight
            
            if weighted_score > best_score:
                best_score = weighted_score
                best_thresh = thresh
        
        optimal_thresholds[class_idx] = best_thresh
    
    return optimal_thresholds

def apply_ovr_thresholds_improved(probabilities, optimal_thresholds, strategy='margin_aware'):
    """Improved threshold application with better handling of multiple classes above threshold."""
    n_samples, n_classes = probabilities.shape
    predictions = np.full(n_samples, -1)
    
    for i in range(n_samples):
        sample_probs = probabilities[i]
        
        threshold_margins = {}
        for class_idx, threshold in optimal_thresholds.items():
            if sample_probs[class_idx] > threshold:
                margin = sample_probs[class_idx] - threshold
                threshold_margins[class_idx] = margin
        
        if len(threshold_margins) == 0:
            predictions[i] = np.argmax(sample_probs)
        elif len(threshold_margins) == 1:
            predictions[i] = list(threshold_margins.keys())[0]
        else:
            if strategy == 'margin_aware':
                best_class = max(threshold_margins.items(), key=lambda x: x[1])[0]
                predictions[i] = best_class
            elif strategy == 'ratio_aware':
                ratios = {cls: sample_probs[cls]/optimal_thresholds[cls] 
                         for cls in threshold_margins.keys()}
                best_class = max(ratios.items(), key=lambda x: x[1])[0]
                predictions[i] = best_class
            else:
                candidates = list(threshold_margins.keys())
                candidate_probs = [sample_probs[c] for c in candidates]
                predictions[i] = candidates[np.argmax(candidate_probs)]
    
    return predictions

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def create_comparison_plot_with_selection(df, output_dir, title):
    """Create a comparison plot highlighting the selected method (Probability Averaging)."""
    metrics = ['f1_macro', 'balanced_accuracy', 'accuracy', 'f1_weighted', 'auc_macro', 'auc_micro']
    available_metrics = [m for m in metrics if m in df.columns and df[m].notna().any()]
    
    n_metrics = len(available_metrics)
    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    plt.figure(figsize=(18, 6 * n_rows))
    
    for i, metric in enumerate(available_metrics, 1):
        plt.subplot(n_rows, n_cols, i)
        
        valid_data = df[df[metric].notna()]
        
        bars = plt.bar(range(len(valid_data)), valid_data[metric])
        
        # Highlight Probability Averaging in blue instead of best performer
        for j, model_name in enumerate(valid_data['model_name']):
            if model_name == SELECTED_FUSION_METHOD:
                bars[j].set_color('blue')
                bars[j].set_alpha(0.8)
        
        plt.title(f'{metric.replace("_", " ").title()}')
        plt.ylabel('Score')
        plt.xticks(range(len(valid_data)), valid_data['model_name'], rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        
        for j, value in enumerate(valid_data[metric]):
            plt.text(j, value + 0.01, f'{value:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.suptitle(f"{title} (Selected: {SELECTED_FUSION_METHOD})", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{title.lower().replace(' ', '_').replace('-', '')}.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()

def create_comparison_plot(df, output_dir, title):
    """Create a comparison plot for the given dataframe including AUC metrics."""
    metrics = ['f1_macro', 'balanced_accuracy', 'accuracy', 'f1_weighted', 'auc_macro', 'auc_micro']
    available_metrics = [m for m in metrics if m in df.columns and df[m].notna().any()]
    
    n_metrics = len(available_metrics)
    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    plt.figure(figsize=(18, 6 * n_rows))
    
    for i, metric in enumerate(available_metrics, 1):
        plt.subplot(n_rows, n_cols, i)
        
        valid_data = df[df[metric].notna()]
        
        bars = plt.bar(range(len(valid_data)), valid_data[metric])
        
        if len(valid_data) > 0:
            best_idx = valid_data[metric].idxmax()
            best_pos = valid_data.index.get_loc(best_idx)
            bars[best_pos].set_color('red')
            bars[best_pos].set_alpha(0.8)
        
        plt.title(f'{metric.replace("_", " ").title()}')
        plt.ylabel('Score')
        plt.xticks(range(len(valid_data)), valid_data['model_name'], rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        
        for j, value in enumerate(valid_data[metric]):
            plt.text(j, value + 0.01, f'{value:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{title.lower().replace(' ', '_').replace('-', '')}.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()

def create_threshold_analysis_plot(df, output_dir, method_name):
    """Create detailed analysis plot for threshold strategies."""
    baseline_row = df[df['model_name'].str.contains('No Threshold Optimization')]
    if len(baseline_row) == 0:
        print("Warning: No baseline found for threshold analysis plot")
        return
    
    baseline_f1 = baseline_row['f1_macro'].iloc[0]
    
    improvements = []
    for _, row in df.iterrows():
        if 'No Threshold Optimization' not in row['model_name']:
            improvement = row['f1_macro'] - baseline_f1
            improvements.append({
                'strategy': row['model_name'].replace(f"{method_name} - ", ""),
                'improvement': improvement,
                'improvement_pct': (improvement / baseline_f1) * 100 if baseline_f1 > 0 else 0
            })
    
    if not improvements:
        print("Warning: No threshold strategies found for analysis plot")
        return
    
    plt.figure(figsize=(12, 6))
    strategies = [item['strategy'] for item in improvements]
    improvement_values = [item['improvement_pct'] for item in improvements]
    
    bars = plt.bar(range(len(strategies)), improvement_values)
    
    for i, val in enumerate(improvement_values):
        if val > 0:
            bars[i].set_color('green')
        elif val < 0:
            bars[i].set_color('red')
        else:
            bars[i].set_color('yellow')
    
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    plt.title(f'Threshold Optimization Improvement - {method_name}', fontsize=14)
    plt.ylabel('Improvement (%)')
    plt.xlabel('Strategy')
    plt.xticks(range(len(strategies)), strategies, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    for i, val in enumerate(improvement_values):
        plt.text(i, val + 0.5 if val > 0 else val - 0.5, 
                f'{val:.1f}%', ha='center', va='bottom' if val > 0 else 'top')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "threshold_improvement_analysis.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()

def create_summary_report(fusion_df, threshold_df):
    """Create a comprehensive summary report."""
    print("\n" + "="*80)
    print("CREATING SUMMARY REPORT")
    print("="*80)
    
    # Save individual results
    fusion_df.to_csv(os.path.join(summary_dir, "fusion_methods_results.csv"), index=False)
    threshold_df.to_csv(os.path.join(summary_dir, "threshold_optimization_results.csv"), index=False)
    
    # Create summary report
    with open(os.path.join(summary_dir, "summary_report.txt"), "w") as f:
        f.write(f"{PATHOLOGY_TYPE} PATHOLOGY PROBABILITY AVERAGING FUSION ANALYSIS\n")
        f.write("="*70 + "\n\n")
        
        f.write("ANALYSIS CONFIGURATION\n")
        f.write("-"*30 + "\n")
        f.write(f"Pathology Type: {PATHOLOGY_TYPE}\n")
        f.write(f"Selected Fusion Method: {SELECTED_FUSION_METHOD} (FIXED)\n")
        f.write(f"Comparison Metric: {COMPARISON_METRIC.upper()}\n")
        f.write(f"Random Seed: {RANDOM_SEED}\n\n")
        
        f.write("1. FUSION METHOD PERFORMANCE\n")
        f.write("-"*40 + "\n")
        prob_avg_result = fusion_df[fusion_df['model_name'] == SELECTED_FUSION_METHOD].iloc[0]
        f.write(f"Selected Method: {SELECTED_FUSION_METHOD}\n")
        f.write(f"F1-Macro: {prob_avg_result['f1_macro']:.4f}\n")
        f.write(f"Balanced Accuracy: {prob_avg_result['balanced_accuracy']:.4f}\n")
        if prob_avg_result['auc_macro'] is not None:
            f.write(f"AUC-Macro: {prob_avg_result['auc_macro']:.4f}\n")
            f.write(f"AUC-Micro: {prob_avg_result['auc_micro']:.4f}\n")
        f.write("\n")
        
        f.write("2. THRESHOLD OPTIMIZATION RESULTS\n")
        f.write("-"*40 + "\n")
        best_threshold = threshold_df.loc[threshold_df['f1_macro'].idxmax()]
        f.write(f"Best Threshold Strategy: {best_threshold['model_name']}\n")
        f.write(f"F1-Macro: {best_threshold['f1_macro']:.4f}\n")
        f.write(f"Balanced Accuracy: {best_threshold['balanced_accuracy']:.4f}\n")
        if best_threshold['auc_macro'] is not None:
            f.write(f"AUC-Macro: {best_threshold['auc_macro']:.4f}\n")
            f.write(f"AUC-Micro: {best_threshold['auc_micro']:.4f}\n")
        
        # Calculate improvement over baseline
        baseline = threshold_df[threshold_df['model_name'].str.contains('No Threshold Optimization')]
        if not baseline.empty:
            baseline_f1 = baseline['f1_macro'].iloc[0]
            improvement = best_threshold['f1_macro'] - baseline_f1
            improvement_pct = (improvement / baseline_f1) * 100 if baseline_f1 > 0 else 0
            f.write(f"Improvement over baseline: {improvement:.4f} ({improvement_pct:.1f}%)\n\n")
        
        f.write("3. FINAL RECOMMENDATION\n")
        f.write("-"*40 + "\n")
        f.write(f"Recommended Model: {best_threshold['model_name']}\n")
        f.write(f"Key Performance Metrics:\n")
        f.write(f"  - F1-Macro: {best_threshold['f1_macro']:.4f}\n")
        f.write(f"  - Balanced Accuracy: {best_threshold['balanced_accuracy']:.4f}\n")
        f.write(f"  - Accuracy: {best_threshold['accuracy']:.4f}\n")
        f.write(f"  - F1-Weighted: {best_threshold['f1_weighted']:.4f}\n")
        if best_threshold['auc_macro'] is not None:
            f.write(f"  - AUC-Macro: {best_threshold['auc_macro']:.4f}\n")
            f.write(f"  - AUC-Micro: {best_threshold['auc_micro']:.4f}\n")
        
        f.write(f"\n4. PER-CLASS ANALYSIS AVAILABLE\n")
        f.write("-"*40 + "\n")
        f.write(f"Detailed per-class metrics saved in: {per_class_dir}\n")
        f.write(f"  - Fusion methods per-class analysis\n")
        f.write(f"  - Threshold optimization per-class analysis\n")
        f.write(f"  - Per-class comparison visualizations\n")
        f.write(f"  - Per-class ranking and summary statistics\n")

def create_final_summary_plot(fusion_df, threshold_df):
    """Create a comprehensive summary visualization."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Fusion Methods Comparison (F1-Macro) - highlight Probability Averaging
    ax = axes[0, 0]
    fusion_sorted = fusion_df.sort_values('f1_macro', ascending=True)
    y_pos = np.arange(len(fusion_sorted))
    bars = ax.barh(y_pos, fusion_sorted['f1_macro'])
    
    # Highlight Probability Averaging
    for j, model_name in enumerate(fusion_sorted['model_name']):
        if model_name == SELECTED_FUSION_METHOD:
            bars[j].set_color('blue')
            bars[j].set_alpha(0.8)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(fusion_sorted['model_name'])
    ax.set_xlabel('F1-Macro Score')
    ax.set_title(f'Phase 1: Fusion Methods Comparison\n(Selected: {SELECTED_FUSION_METHOD})')
    ax.grid(True, alpha=0.3, axis='x')
    
    for i, value in enumerate(fusion_sorted['f1_macro']):
        ax.text(value + 0.002, i, f'{value:.3f}', va='center')
    
    # 2. Threshold Optimization Results
    ax = axes[0, 1]
    threshold_sorted = threshold_df.sort_values('f1_macro', ascending=True)
    y_pos = np.arange(len(threshold_sorted))
    bars = ax.barh(y_pos, threshold_sorted['f1_macro'])
    
    # Highlight best threshold strategy
    best_thresh_idx = threshold_sorted['f1_macro'].idxmax()
    best_thresh_pos = threshold_sorted.index.get_loc(best_thresh_idx)
    bars[best_thresh_pos].set_color('green')
    bars[best_thresh_pos].set_alpha(0.8)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels([name.replace("Probability Averaging - ", "") for name in threshold_sorted['model_name']])
    ax.set_xlabel('F1-Macro Score')
    ax.set_title('Phase 2: Threshold Optimization\n(Probability Averaging)')
    ax.grid(True, alpha=0.3, axis='x')
    
    for i, value in enumerate(threshold_sorted['f1_macro']):
        ax.text(value + 0.002, i, f'{value:.3f}', va='center')
    
    # 3. AUC Comparison (if available)
    ax = axes[1, 0]
    if 'auc_macro' in fusion_df.columns and fusion_df['auc_macro'].notna().any():
        valid_auc = fusion_df[fusion_df['auc_macro'].notna()].sort_values('auc_macro', ascending=True)
        y_pos = np.arange(len(valid_auc))
        bars = ax.barh(y_pos, valid_auc['auc_macro'])
        
        # Highlight Probability Averaging
        for j, model_name in enumerate(valid_auc['model_name']):
            if model_name == SELECTED_FUSION_METHOD:
                bars[j].set_color('blue')
                bars[j].set_alpha(0.8)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(valid_auc['model_name'])
        ax.set_xlabel('AUC-Macro Score')
        ax.set_title('AUC-Macro Comparison')
        ax.grid(True, alpha=0.3, axis='x')
        
        for i, value in enumerate(valid_auc['auc_macro']):
            ax.text(value + 0.002, i, f'{value:.3f}', va='center')
    else:
        ax.text(0.5, 0.5, 'AUC metrics not available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('AUC-Macro Comparison')
    
    # 4. Key Metrics Summary
    ax = axes[1, 1]
    ax.axis('off')
    
    # Get final best model
    final_best = threshold_df.loc[threshold_df['f1_macro'].idxmax()]
    
    summary_text = f"""
FINAL RESULTS SUMMARY

Fixed Fusion Method:
{SELECTED_FUSION_METHOD}

Best Threshold Strategy:
{final_best['model_name'].replace("Probability Averaging - ", "")}

Final Performance:
• F1-Macro: {final_best['f1_macro']:.4f}
• Balanced Accuracy: {final_best['balanced_accuracy']:.4f}
• Accuracy: {final_best['accuracy']:.4f}
"""
    
    if final_best['auc_macro'] is not None:
        summary_text += f"• AUC-Macro: {final_best['auc_macro']:.4f}\n"
        summary_text += f"• AUC-Micro: {final_best['auc_micro']:.4f}\n"
    
    summary_text += f"\nPer-Class Analysis:\n• Available in {per_class_dir}\n• Detailed breakdowns by class\n• Comparative visualizations"
    
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=12, 
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.7))
    
    plt.suptitle(f'{PATHOLOGY_TYPE} Pathology - Probability Averaging Fusion Analysis', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "final_analysis_summary.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution function with fixed Probability Averaging selection and per-class analysis."""
    
    # Phase 1: Evaluate all fusion methods but always select Probability Averaging
    fusion_df, selected_method_name, selected_method_data = evaluate_fusion_methods_for_comparison()
    
    # Phase 2: Optimize thresholds for Probability Averaging
    threshold_df = evaluate_threshold_strategies_for_probability_averaging(selected_method_data)
    
    # Phase 3: Create comprehensive summary
    create_summary_report(fusion_df, threshold_df)
    create_final_summary_plot(fusion_df, threshold_df)
    
    print("\n" + "="*80)
    print(f"{PATHOLOGY_TYPE} PROBABILITY AVERAGING ANALYSIS WITH PER-CLASS METRICS COMPLETE")
    print("="*80)
    print(f"\n📁 Results saved in: {fusion_results_dir}")
    print(f"   📂 00_summary/ - Final results and recommendations")
    print(f"   📂 01_fusion_methods_evaluation/ - All fusion methods comparison")
    print(f"   📂 02_probability_averaging_threshold_optimization/ - Threshold strategies")
    print(f"   📂 03_per_class_metrics/ - Detailed per-class analysis")
    print(f"      📂 01_fusion_methods/ - Per-class metrics for fusion methods")
    print(f"      📂 02_threshold_optimization/ - Per-class metrics for threshold strategies")
    
    print(f"\n🎯 FIXED FUSION METHOD: {SELECTED_FUSION_METHOD}")
    
    best_overall = threshold_df.loc[threshold_df['f1_macro'].idxmax()]
    print(f"\n🏆 FINAL RECOMMENDED MODEL: {best_overall['model_name']}")
    print(f"   F1-Macro: {best_overall['f1_macro']:.4f}")
    print(f"   Balanced Accuracy: {best_overall['balanced_accuracy']:.4f}")
    if best_overall['auc_macro'] is not None:
        print(f"   AUC-Macro: {best_overall['auc_macro']:.4f}")
    
    print(f"\n📊 PER-CLASS ANALYSIS:")
    print(f"   - Per-class precision, recall, F1-score, and AUC for all models")
    print(f"   - Heatmaps showing performance across classes")
    print(f"   - Bar charts comparing models for each class")
    print(f"   - Summary statistics and rankings by class")
    print(f"   - CSV files with detailed breakdowns")
    
    return fusion_df, threshold_df, selected_method_name

# =============================================================================
# LOAD DATA AND RUN
# =============================================================================

if __name__ == "__main__":
    # Load ground truth data
    train_fusion_ground_truth, val_fusion_ground_truth, label_map = replicate_model_splits()
    test_fusion_ground_truth = load_test_fusion_ground_truth()
    
    # Load individual model data
    print(f"Loading {PATHOLOGY_TYPE} text model data...")
    text_train_data = load_fusion_data(text_results_dir, "text_fusion_data_train.pkl")
    text_test_data = load_fusion_data(text_results_dir, "text_fusion_data_test.pkl")
    
    print(f"Loading {PATHOLOGY_TYPE} image model data...")
    image_train_data = load_fusion_data(image_results_dir, "image_fusion_data_train.pkl")
    image_test_data = load_fusion_data(image_results_dir, "image_fusion_data_test.pkl")
    
    # Run analysis with fixed Probability Averaging selection and per-class metrics
    fusion_results, threshold_results, selected_method = main()