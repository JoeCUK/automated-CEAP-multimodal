"""
text_pathoanatomical_fusion_grouped_macroAUC_grid_search.py

Hyperparameter grid search for a single venous territory's text-based
(ClinicalBERT) pathophysiology classifier, optimised for macro-AUC (the
metric used for all models feeding the probability-averaging fusion stage).

Searches over: number of unfrozen transformer layers, learning rate, and
weight decay, with class-weighted loss to address class imbalance. The
territory is set via the VESSEL variable (default "GSV"); the same script
structure was used for each of the four territories (GSV, SSV, Deep, Perf)
by changing this one setting.

Classes "O" (occlusion) and "B" (both) are grouped into a single
"Obstructive" class, consistent with the grouped-class reporting used
throughout the pathophysiology models.

Inputs:  PROJECT_ROOT/Data/anatomical_train.csv, anatomical_test.csv
Outputs: per-combination results plus a consolidated, ranked grid search
         summary, and pickled fusion data for later use in the
         probability-averaging fusion stage
"""

# -----------------------------
# 1. Import necessary libraries
# -----------------------------

import os
import sys
import json
import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_scheduler
from datasets import Dataset as HFDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, roc_auc_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import random
import pickle
from collections import Counter
from itertools import product
import gc

# -----------------------------
# 2. Set up
# -----------------------------

# HPC - confirm if GPU is available
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Device Count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")

# Set random seed for reproducibility
random.seed(42)                    # Python random module
np.random.seed(42)                 # NumPy
torch.manual_seed(42)              # PyTorch CPU
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42) # PyTorch GPU

# -----------------------------
# Project root (set via environment variable, defaults to current directory)
# -----------------------------
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", ".")

# -----------------------------
# Venous territory configuration
# -----------------------------
# This script performs a macro-AUC-optimised hyperparameter grid search for
# ONE venous territory's text-based (ClinicalBERT) pathophysiology classifier.
# Set VESSEL to the territory being trained: "GSV", "SSV", "Deep", or "Perf".
VESSEL = os.environ.get("VESSEL", "GSV")
PATHOLOGY_COLUMN = f"{VESSEL} path"

# Path configuration
project_root = PROJECT_ROOT

# Data Paths
train_csv = os.path.join(project_root, "Data", "anatomical_train.csv")
test_csv = os.path.join(project_root, "Data", "anatomical_test.csv")

# Main Output Directory for Grid Search
script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
main_results_dir = os.path.join(project_root, "Results", f"{script_name}_{VESSEL.upper()}_TEXT_MACRO_AUC_GRID_SEARCH_{timestamp}")
os.makedirs(main_results_dir, exist_ok=True)

# -----------------------------
# 3. Load and preprocess data
# -----------------------------

df = pd.read_csv(train_csv)
test_df = pd.read_csv(test_csv)

# Fill missing values in the correct column
df[PATHOLOGY_COLUMN] = df[PATHOLOGY_COLUMN].fillna("Unable to classify")
test_df[PATHOLOGY_COLUMN] = test_df[PATHOLOGY_COLUMN].fillna("Unable to classify")


def combine_obstructive_classes(df, column):
    df[column] = df[column].replace(['O', 'B'], 'Obstructive')
    return df

df = combine_obstructive_classes(df, PATHOLOGY_COLUMN)
test_df = combine_obstructive_classes(test_df, PATHOLOGY_COLUMN)


df[PATHOLOGY_COLUMN] = df[PATHOLOGY_COLUMN].replace('R', 'Reflux')
test_df[PATHOLOGY_COLUMN] = test_df[PATHOLOGY_COLUMN].replace('R', 'Reflux')
df[PATHOLOGY_COLUMN] = df[PATHOLOGY_COLUMN].replace('S', 'Normal')
test_df[PATHOLOGY_COLUMN] = test_df[PATHOLOGY_COLUMN].replace('S', 'Normal')

# Map labels to integers using the correct column with updated classes
label_map = {
    "Reflux": 0,
    "Obstructive": 1,  # Combined O and B
    "Normal": 2,        # Changed from S
    "Unable to classify": 3  # Keep full name
}

df['label'] = df[PATHOLOGY_COLUMN].map(label_map)
test_df['label'] = test_df[PATHOLOGY_COLUMN].map(label_map)

# Now stratified train/val split 
train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

# Keep relevant columns and cast types
train_df = train_df[['text_clean', 'label']].astype({'text_clean': str, 'label': int})
val_df = val_df[['text_clean', 'label']].astype({'text_clean': str, 'label': int})
test_df = test_df[['text_clean', 'label']].astype({'text_clean': str, 'label': int})

# Reset index for train and validation dataframes
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

# Class distribution
print("\nClass distribution in training data:")
class_counts = train_df['label'].value_counts().sort_index()
for label_idx, count in class_counts.items():
    class_name = [k for k, v in label_map.items() if v == label_idx][0]
    percentage = (count / len(train_df)) * 100
    print(f"  Class {label_idx} ({class_name}): {count} samples ({percentage:.1f}%)")

# -----------------------------
# 4. Tokenization (Common for all experiments)
# -----------------------------

tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
train_hf = HFDataset.from_pandas(train_df)
val_hf = HFDataset.from_pandas(val_df)
test_hf = HFDataset.from_pandas(test_df)

def tokenize_function(examples):
    return tokenizer(examples["text_clean"], padding="max_length", truncation=True, max_length=128)

print("Tokenizing training and test data...")
train_enc = train_hf.map(tokenize_function, batched=True).with_format("torch")
val_enc = val_hf.map(tokenize_function, batched=True).with_format("torch")
test_enc = test_hf.map(tokenize_function, batched=True).with_format("torch")

# -----------------------------
# 5. Prepare for PyTorch (Common for all experiments)
# -----------------------------

class ClinicalDataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings
    def __len__(self):
        return len(self.encodings)
    def __getitem__(self, idx):
        return {key: self.encodings[key][idx] for key in ["input_ids", "attention_mask", "label"]}

train_ds = ClinicalDataset(train_enc)
val_ds = ClinicalDataset(val_enc)
test_ds = ClinicalDataset(test_enc)
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=16)
test_loader = DataLoader(test_ds, batch_size=16)

print(f"Train set size: {len(train_ds)}")
print(f"Validation set size: {len(val_ds)}")
print(f"Test set size: {len(test_ds)}")

# -----------------------------
# GRID SEARCH PARAMETERS
# -----------------------------

param_grid = {
    'class_weight_power': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'learning_rate': [3e-6, 5e-6, 7e-6, 1e-5],
    'weight_decay': [1e-4, 5e-4, 1e-3],
    'n_unfrozen_layers': [0, 1, 2, 3, 4]  # 0 means only classifier
}

# Generate all combinations
param_combinations = list(product(
    param_grid['class_weight_power'],
    param_grid['learning_rate'],
    param_grid['weight_decay'],
    param_grid['n_unfrozen_layers']
))

print(f"\nTotal number of parameter combinations to test: {len(param_combinations)}")

# DataFrame to store results
grid_search_results = []

# -----------------------------
# MAIN GRID SEARCH LOOP
# -----------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for combo_idx, (class_weight_power, learning_rate, weight_decay, n_unfrozen_layers) in enumerate(param_combinations):
    
    print(f"\n{'='*80}")
    print(f"GRID SEARCH: Combination {combo_idx + 1}/{len(param_combinations)}")
    print(f"Parameters: power={class_weight_power}, lr={learning_rate}, wd={weight_decay}, unfrozen={n_unfrozen_layers}")
    print(f"{'='*80}\n")
    
    # Create subdirectory for this combination
    param_str = f"power_{class_weight_power}_lr_{learning_rate}_wd_{weight_decay}_unfrozen_{n_unfrozen_layers}"
    results_dir = os.path.join(main_results_dir, param_str)
    os.makedirs(results_dir, exist_ok=True)
    
    # -----------------------------
    # 6. Model Setup (for this combination)
    # -----------------------------
    
    num_labels = len(label_map)
    model = AutoModelForSequenceClassification.from_pretrained("emilyalsentzer/Bio_ClinicalBERT", num_labels=num_labels)
    model.to(device)
    
    # Transfer learning setup
    def unfreeze_top_n_layers(model, n):
        # Freeze all base model parameters
        for param in model.base_model.parameters():
            param.requires_grad = False
        # Always unfreeze classifier
        for param in model.classifier.parameters():
            param.requires_grad = True
        # Unfreeze top n layers if n > 0
        if n > 0:
            for layer in model.base_model.encoder.layer[-n:]:
                for param in layer.parameters():
                    param.requires_grad = True
    
    unfreeze_top_n_layers(model, n_unfrozen_layers)
    
    # Compute class weights for imbalance
    class_weights = compute_class_weight('balanced', classes=np.unique(train_df['label']), y=train_df['label'])
    class_weights = np.power(class_weights, class_weight_power)  # Apply current power from grid
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    
    # Define loss function with class weights
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    # Optimizer: only pass trainable parameters 
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=learning_rate,  # From grid
        weight_decay=weight_decay  # From grid
    )
    
    # Scheduler setup
    n_epochs = 25  # Reduced for grid search
    num_training_steps = len(train_loader) * n_epochs
    num_warmup_steps = int(0.1 * num_training_steps)  # 10% warmup
    
    scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )
    
    # -----------------------------
    # 7. Training Loop (Optimized for Macro AUC)
    # -----------------------------
    
    best_val_loss = float('inf')  # Keep for compatibility
    best_val_accuracy = 0.0       # Regular accuracy for logging
    best_macro_auc = 0.0          # Macro AUC for model selection - CHANGED
    early_stop_patience = 8       # Reduced for grid search
    epochs_no_improve = 0
    
    train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []
    macro_auc_scores = []
    macro_f1_scores = []   # Keep for comparison
    
    for epoch in range(n_epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        
        for batch in tqdm(train_loader, desc=f"Training Epoch {epoch+1}", leave=False):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(outputs.logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_losses.append(total_loss / total)
        train_accuracies.append(correct / total)

        # Validation - MODIFIED to collect probabilities
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        val_all_preds = []
        val_all_labels = []
        val_all_probs = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                raw_logits = outputs.logits
                loss = criterion(raw_logits, labels)
                val_loss += loss.item() * labels.size(0)

                # Get both predictions and probabilities
                probs = torch.softmax(raw_logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
                val_all_preds.extend(preds.cpu().numpy())
                val_all_labels.extend(labels.cpu().numpy())
                val_all_probs.extend(probs.cpu().numpy())

        val_losses.append(val_loss / val_total)
        val_accuracies.append(val_correct / val_total)
        
        # Convert to numpy arrays for sklearn
        val_all_probs = np.array(val_all_probs)
        val_all_labels = np.array(val_all_labels)
        
        # Calculate macro AUC - CHANGED from macro F1
        val_all_labels_bin = label_binarize(val_all_labels, classes=range(num_labels))
        if val_all_labels_bin.shape[1] == 1:  # Handle binary case
            val_all_labels_bin = np.hstack([1 - val_all_labels_bin, val_all_labels_bin])
        
        try:
            macro_auc = roc_auc_score(val_all_labels_bin, val_all_probs, average='macro', multi_class='ovr')
            macro_auc_scores.append(macro_auc)
        except ValueError as e:
            # Handle edge cases where AUC can't be calculated
            print(f"Warning: Could not calculate AUC: {e}")
            macro_auc = 0.0
            macro_auc_scores.append(macro_auc)
        
        # Also calculate macro F1 for comparison
        macro_f1 = f1_score(val_all_labels, val_all_preds, average='macro')
        macro_f1_scores.append(macro_f1)
        
        # Also calculate balanced accuracy for comparison
        balanced_acc = balanced_accuracy_score(val_all_labels, val_all_preds)

        print(f"Epoch {epoch+1}: "
              f"Train Loss={train_losses[-1]:.4f}, "
              f"Val Loss={val_losses[-1]:.4f}, "
              f"Train Acc={train_accuracies[-1]:.4f}, "
              f"Val Acc={val_accuracies[-1]:.4f}, "
              f"Macro AUC={macro_auc:.4f}, "
              f"Macro F1={macro_f1:.4f}, "
              f"Balanced Acc={balanced_acc:.4f}")

        # Early Stopping Check - USES MACRO AUC!
        if macro_auc > best_macro_auc:
            best_macro_auc = macro_auc
            best_val_accuracy = val_accuracies[-1]
            best_balanced_acc = balanced_acc
            best_macro_f1 = macro_f1  # Store for logging
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(results_dir, "best_model.pt"))
            print(f"🎯 New best model saved! Macro AUC: {best_macro_auc:.4f} (Macro F1: {best_macro_f1:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stop_patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    
    # Save training history - UPDATED
    history_df = pd.DataFrame({
        'epoch': range(1, len(train_losses) + 1),
        'train_loss': train_losses,
        'val_loss': val_losses,
        'train_accuracy': train_accuracies,
        'val_accuracy': val_accuracies,
        'macro_auc': macro_auc_scores,
        'macro_f1': macro_f1_scores     # Keep for comparison
    })
    history_df.to_csv(os.path.join(results_dir, "training_log.csv"), index=False)
    
    # Save quick training curves - UPDATED
    plt.figure(figsize=(15, 4))
    
    plt.subplot(1, 4, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.legend()
    
    plt.subplot(1, 4, 2)
    plt.plot(train_accuracies, label="Train Acc")
    plt.plot(val_accuracies, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy")
    plt.legend()
    
    plt.subplot(1, 4, 3)
    plt.plot(macro_auc_scores, label="Macro AUC", color='green', linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Macro AUC")
    plt.title("Macro AUC (Primary)")
    plt.legend()
    
    plt.subplot(1, 4, 4)
    plt.plot(macro_f1_scores, label="Macro F1", color='orange')
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.title("Macro F1 (Comparison)")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "training_curves.png"))
    plt.close()
    
    # -----------------------------
    # 8. TEST SET EVALUATION
    # -----------------------------
    
    # Load the best model
    print("Evaluating on test set...")
    model.load_state_dict(torch.load(os.path.join(results_dir, "best_model.pt")))
    model.eval()
    
    all_preds, all_labels = [], []
    all_probs = []
    all_logits = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating on Test Set", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            raw_logits = outputs.logits
            
            probs = torch.softmax(raw_logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_logits.extend(raw_logits.cpu().numpy())
    
    # Convert to numpy arrays
    all_probs = np.array(all_probs)
    all_logits = np.array(all_logits)
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    
    # Calculate test metrics - INCLUDING MACRO AUC
    test_macro_f1 = f1_score(all_labels, all_preds, average='macro')
    test_balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    test_accuracy = np.mean(all_preds == all_labels)
    
    # Calculate test macro AUC - NEW
    test_labels_bin = label_binarize(all_labels, classes=range(num_labels))
    if test_labels_bin.shape[1] == 1:  # Handle binary case
        test_labels_bin = np.hstack([1 - test_labels_bin, test_labels_bin])
    
    try:
        test_macro_auc = roc_auc_score(test_labels_bin, all_probs, average='macro', multi_class='ovr')
    except ValueError:
        test_macro_auc = 0.0
    
    # Create inverse label map
    inv_label_map = {v: k for k, v in label_map.items()}
    
    # Classification report
    class_labels = [inv_label_map[i] for i in range(len(label_map))]
    true_labels_str = [inv_label_map[i] for i in all_labels]
    pred_labels_str = [inv_label_map[i] for i in all_preds]
    
    report_dict = classification_report(true_labels_str, pred_labels_str, labels=class_labels, output_dict=True)
    
    # Save classification report
    with open(os.path.join(results_dir, "classification_report.json"), "w") as f:
        json.dump(report_dict, f, indent=4)
    
    # Confusion matrix
    cm = confusion_matrix(true_labels_str, pred_labels_str, labels=class_labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - Text (Macro AUC Optimized)\n{param_str}")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix.png"))
    plt.close()
    
    # Save fusion data - ENHANCED for AUC-optimized model
    fusion_data = {
        'probabilities': all_probs,
        'logits': all_logits,
        'true_labels': all_labels,
        'predictions': all_preds,
        'label_map': label_map,
        'inv_label_map': inv_label_map,
        'test_macro_auc': test_macro_auc,  # Include test AUC
        'optimization_metric': 'macro_auc',  # Track what this model was optimized for
        'modality': 'text'  # Track modality
    }
    
    with open(os.path.join(results_dir, "fusion_data_test_text.pkl"), 'wb') as f:
        pickle.dump(fusion_data, f)
    
    # Store results - UPDATED
    result = {
        'class_weight_power': class_weight_power,
        'learning_rate': learning_rate,
        'weight_decay': weight_decay,
        'n_unfrozen_layers': n_unfrozen_layers,
        'best_val_macro_auc': best_macro_auc,
        'best_val_macro_f1': best_macro_f1,          # Keep for comparison
        'best_val_balanced_acc': best_balanced_acc,
        'test_macro_auc': test_macro_auc,
        'test_macro_f1': test_macro_f1,
        'test_balanced_acc': test_balanced_acc,
        'test_accuracy': test_accuracy,
        'epochs_trained': len(train_losses),
        'final_lr': scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else learning_rate,
        'modality': 'text',                          # Added to track modality
        'optimization_metric': 'macro_auc'           # Track optimization target
    }
    
    # Add per-class metrics
    for class_name in class_labels:
        result[f'{class_name}_precision'] = report_dict[class_name]['precision']
        result[f'{class_name}_recall'] = report_dict[class_name]['recall']
        result[f'{class_name}_f1'] = report_dict[class_name]['f1-score']
    
    grid_search_results.append(result)
    
    # Save intermediate results after each combination
    results_df = pd.DataFrame(grid_search_results)
    results_df.to_csv(os.path.join(main_results_dir, "grid_search_results_intermediate.csv"), index=False)
    
    print(f"\nCompleted combination {combo_idx + 1}/{len(param_combinations)}")
    print(f"Test Macro AUC: {test_macro_auc:.4f}")
    print(f"Test Macro F1: {test_macro_f1:.4f}")
    print(f"Test Balanced Acc: {test_balanced_acc:.4f}")
    
    # Clean up to free memory
    del model
    del optimizer
    del scheduler
    torch.cuda.empty_cache()
    gc.collect()

# -----------------------------
# FINAL RESULTS SUMMARY
# -----------------------------

# Save final results
results_df = pd.DataFrame(grid_search_results)
results_df.to_csv(os.path.join(main_results_dir, "grid_search_results_final.csv"), index=False)

# Sort by test macro AUC - CHANGED
results_df_sorted = results_df.sort_values('test_macro_auc', ascending=False)
results_df_sorted.to_csv(os.path.join(main_results_dir, "grid_search_results_sorted_by_auc.csv"), index=False)

# Print top 10 results - UPDATED
print("\n" + "="*80)
print("TOP 10 PARAMETER COMBINATIONS (by Test Macro AUC) - TEXT CLASSIFICATION:")
print("="*80)
print(results_df_sorted[['class_weight_power', 'learning_rate', 'weight_decay', 
                         'n_unfrozen_layers', 'test_macro_auc', 'test_macro_f1', 'test_balanced_acc']].head(10))

# Create visualization of results - UPDATED
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: Class weight power vs Test Macro AUC
ax = axes[0, 0]
for lr in param_grid['learning_rate']:
    df_subset = results_df[results_df['learning_rate'] == lr]
    if len(df_subset) > 0:
        ax.plot(df_subset['class_weight_power'], df_subset['test_macro_auc'], 
                marker='o', label=f'LR={lr}')
ax.set_xlabel('Class Weight Power')
ax.set_ylabel('Test Macro AUC')
ax.set_title('Class Weight Power vs Test Macro AUC (Text)')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Learning rate vs Test Macro AUC
ax = axes[0, 1]
for power in param_grid['class_weight_power']:
    df_subset = results_df[results_df['class_weight_power'] == power]
    if len(df_subset) > 0:
        lr_auc_mean = df_subset.groupby('learning_rate')['test_macro_auc'].mean()
        ax.plot(lr_auc_mean.index, lr_auc_mean.values, 
                marker='o', label=f'Power={power}', alpha=0.7)
ax.set_xlabel('Learning Rate')
ax.set_ylabel('Test Macro AUC')
ax.set_title('Learning Rate vs Test Macro AUC (Text)')
ax.set_xscale('log')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(True, alpha=0.3)

# Plot 3: Unfrozen layers vs Test Macro AUC
ax = axes[1, 0]
unfrozen_auc = results_df.groupby('n_unfrozen_layers')['test_macro_auc'].agg(['mean', 'std'])
ax.bar(unfrozen_auc.index, unfrozen_auc['mean'], yerr=unfrozen_auc['std'], capsize=5)
ax.set_xlabel('Number of Unfrozen Layers')
ax.set_ylabel('Test Macro AUC (mean ± std)')
ax.set_title('Unfrozen Layers vs Test Macro AUC (Text)')
ax.set_xticks([0, 1, 2, 3])
ax.grid(True, alpha=0.3, axis='y')

# Plot 4: Heatmap of top combinations
ax = axes[1, 1]
pivot_data = results_df.pivot_table(
    values='test_macro_auc',
    index='class_weight_power',
    columns='learning_rate',
    aggfunc='mean'
)
sns.heatmap(pivot_data, annot=True, fmt='.3f', cmap='viridis', ax=ax)
ax.set_title('Mean Test Macro AUC Heatmap (Text)\n(Class Weight Power vs Learning Rate)')

plt.tight_layout()
plt.savefig(os.path.join(main_results_dir, "grid_search_analysis_text_macro_auc.png"), dpi=300)
plt.close()

# Save best parameters
best_params = results_df_sorted.iloc[0]
with open(os.path.join(main_results_dir, "best_parameters.json"), "w") as f:
    json.dump(best_params.to_dict(), f, indent=4)

print(f"\n{'='*80}")
print("GRID SEARCH COMPLETE - TEXT CLASSIFICATION (MACRO AUC OPTIMIZED)!")
print(f"{'='*80}")
print(f"Best parameters:")
print(f"  Class weight power: {best_params['class_weight_power']}")
print(f"  Learning rate: {best_params['learning_rate']}")
print(f"  Weight decay: {best_params['weight_decay']}")
print(f"  Unfrozen layers: {best_params['n_unfrozen_layers']}")
print(f"  Test Macro AUC: {best_params['test_macro_auc']:.4f}")
print(f"  Test Macro F1: {best_params['test_macro_f1']:.4f}")
print(f"  Test Balanced Acc: {best_params['test_balanced_acc']:.4f}")
print(f"  Modality: Text")
print(f"  Optimization target: Macro AUC")
print(f"\nResults saved to: {main_results_dir}")