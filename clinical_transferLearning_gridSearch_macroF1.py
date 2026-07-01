"""
clinical_transferLearning_gridSearch_macroF1.py

Hyperparameter grid search for the clinical CEAP (C-score) ClinicalBERT
classifier, optimised for macro-F1 (the primary metric for the clinical
classification task, as opposed to macro-AUC used for the pathophysiology
fusion models).

Searches over: number of unfrozen transformer layers, learning rate, and
weight decay. Each combination is trained independently and evaluated on
the held-out test set; results across all combinations are summarised and
ranked at the end of the script.

Inputs:  PROJECT_ROOT/Data/clinical_train_balanced.xlsx, clinical_test.xlsx
Outputs: per-combination results (model weights, metrics, plots) plus a
         consolidated grid_search_results_*.csv ranking all combinations
"""

# 1. Import necessary libraries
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
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, roc_auc_score, f1_score, balanced_accuracy_score
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import random
from itertools import product
import gc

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

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Load and preprocess data
train_df = pd.read_excel(os.path.join(PROJECT_ROOT, "Data", "clinical_train_balanced.xlsx"))
test_df = pd.read_excel(os.path.join(PROJECT_ROOT, "Data", "clinical_test.xlsx"))

# 3. Encode labels before splitting
label_map = {
    2: 0,
    3: 1,
    4: 2,
    5: 3,
    6: 4,
    9: 5
}
inv_label_map = {v: k for k, v in label_map.items()}
train_df['label'] = train_df['Clinical'].map(label_map)

# Now you can stratify safely
train_df, val_df = train_test_split(train_df, test_size=0.2, stratify=train_df['label'], random_state=42)
test_df['label'] = test_df['Clinical'].map(label_map)

# Retain only necessary columns and ensure correct types
train_df = train_df[['text_clean', 'label']].astype({'text_clean': str, 'label': int})
val_df = val_df[['text_clean', 'label']].astype({'text_clean': str, 'label': int})
test_df = test_df[['text_clean', 'label']].astype({'text_clean': str, 'label': int})

# 4. Tokenization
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

# 5. Prepare for PyTorch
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

print(f"Train set size: {len(train_ds)}")
print(f"Validation set size: {len(val_ds)}")
print(f"Test set size: {len(test_ds)}")
print(f"Test set true label counts:\n{test_df['label'].value_counts().sort_index()}")

# Main Output Directory for Grid Search
script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
main_results_dir = f"../Results/{script_name}_GRID_SEARCH_MACRO_F1_{timestamp}"
os.makedirs(main_results_dir, exist_ok=True)

# -----------------------------
# GRID SEARCH PARAMETERS
# -----------------------------

param_grid = {
    'n_unfrozen_layers': [5, 6, 7, 8],
    'learning_rate': [1e-5, 2e-5, 3e-5],
    'weight_decay': [0.0, 0.01, 0.05]
}

# Generate all combinations
param_combinations = list(product(
    param_grid['n_unfrozen_layers'],
    param_grid['learning_rate'],
    param_grid['weight_decay']
))

print(f"\nTotal number of parameter combinations to test: {len(param_combinations)}")

# DataFrame to store results
grid_search_results = []

# -----------------------------
# MAIN GRID SEARCH LOOP
# -----------------------------

for combo_idx, (n_unfrozen_layers, learning_rate, weight_decay) in enumerate(param_combinations):
    
    print(f"\n{'='*80}")
    print(f"GRID SEARCH: Combination {combo_idx + 1}/{len(param_combinations)}")
    print(f"Parameters: unfrozen={n_unfrozen_layers}, lr={learning_rate}, wd={weight_decay}")
    print(f"{'='*80}\n")
    
    # Create subdirectory for this combination
    param_str = f"unfrozen_{n_unfrozen_layers}_lr_{learning_rate}_wd_{weight_decay}"
    results_dir = os.path.join(main_results_dir, param_str)
    os.makedirs(results_dir, exist_ok=True)
    
    # Create DataLoaders for this combination
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16)
    test_loader = DataLoader(test_ds, batch_size=16)
    
    # -----------------------------
    # Model Setup for this combination
    # -----------------------------
    
    num_labels = len(label_map)
    model = AutoModelForSequenceClassification.from_pretrained("emilyalsentzer/Bio_ClinicalBERT", num_labels=num_labels)
    model.to(device)
    
    # Transfer learning setup - unfreeze top n layers of the model
    def unfreeze_top_n_layers(model, n):
        for param in model.base_model.parameters():
            param.requires_grad = False
        for param in model.classifier.parameters():
            param.requires_grad = True
        if n > 0:
            for layer in model.base_model.encoder.layer[-n:]:
                for param in layer.parameters():
                    param.requires_grad = True
    
    unfreeze_top_n_layers(model, n_unfrozen_layers)
    
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    # Early stopping parameters
    best_val_loss = float('inf')     # Keep for compatibility/logging
    best_val_accuracy = 0.0          # Regular accuracy for logging
    best_macro_f1 = 0.0             # Macro F1 for model selection (PRIMARY METRIC)
    best_balanced_acc = 0.0         # Balanced accuracy for logging
    early_stop_patience = 8         # Reduced for grid search
    epochs_no_improve = 0
    early_stop = False
    n_epochs = 25                   # Reduced for grid search       
    
    # Scheduler setup
    num_training_steps = len(train_loader) * n_epochs
    num_warmup_steps = int(0.1 * num_training_steps)  # 10% warmup
    
    scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )
    
    # -----------------------------
    # Training Loop (Optimized for Macro F1)
    # -----------------------------
    
    # Track losses and accuracies
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    macro_f1_scores = []
    balanced_acc_scores = []
    
    print("Starting training...")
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
    
        train_acc = correct / total
        train_losses.append(total_loss / total)
        train_accuracies.append(train_acc)
    
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        val_all_preds = []
        val_all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation", leave=False):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)
    
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                val_loss += loss.item() * labels.size(0)
    
                preds = torch.argmax(outputs.logits, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
                val_all_preds.extend(preds.cpu().numpy())
                val_all_labels.extend(labels.cpu().numpy())
    
        val_acc = val_correct / val_total
        val_losses.append(val_loss / val_total)
        val_accuracies.append(val_acc)
        
        # Calculate macro F1 and balanced accuracy
        macro_f1 = f1_score(val_all_labels, val_all_preds, average='macro')
        balanced_acc = balanced_accuracy_score(val_all_labels, val_all_preds)
        macro_f1_scores.append(macro_f1)
        balanced_acc_scores.append(balanced_acc)
        
        print(f"Epoch {epoch+1}: "
              f"Train Loss={train_losses[-1]:.4f}, "
              f"Val Loss={val_losses[-1]:.4f}, "
              f"Train Acc={train_acc:.4f}, "
              f"Val Acc={val_acc:.4f}, "
              f"Macro F1={macro_f1:.4f}, "
              f"Balanced Acc={balanced_acc:.4f}")
    
        # Early stopping check - USES MACRO F1!
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_val_loss = val_losses[-1]  # Keep for logging
            best_val_accuracy = val_acc
            best_balanced_acc = balanced_acc
            epochs_no_improve = 0
            # Save best model
            torch.save(model.state_dict(), os.path.join(results_dir, "best_model.pt"))
            print(f"🎯 New best model saved! Macro F1: {best_macro_f1:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stop_patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break
    
    # Save loss log and plot
    loss_df = pd.DataFrame({
        "epoch": list(range(1, len(train_losses) + 1)),
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_accuracy": train_accuracies,
        "val_accuracy": val_accuracies,
        "macro_f1": macro_f1_scores,
        "balanced_accuracy": balanced_acc_scores
    })
    loss_df.to_csv(os.path.join(results_dir, "losses.csv"), index=False)
    
    plt.figure(figsize=(15, 4))
    plt.subplot(1, 4, 1)
    plt.plot(loss_df["epoch"], loss_df["train_loss"], label="Train Loss")
    plt.plot(loss_df["epoch"], loss_df["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    
    plt.subplot(1, 4, 2)
    plt.plot(loss_df["epoch"], loss_df["train_accuracy"], label="Train Accuracy")
    plt.plot(loss_df["epoch"], loss_df["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    
    plt.subplot(1, 4, 3)
    plt.plot(loss_df["epoch"], loss_df["macro_f1"], label="Macro F1", color='green', linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.title("Macro F1 (Primary Metric)")
    plt.legend()
    
    plt.subplot(1, 4, 4)
    plt.plot(loss_df["epoch"], loss_df["balanced_accuracy"], label="Balanced Acc", color='orange')
    plt.xlabel("Epoch")
    plt.ylabel("Balanced Accuracy")
    plt.title("Balanced Accuracy")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "training_curves.png"))
    plt.close()
    
    # -----------------------------
    # Model evaluation on test set
    # -----------------------------
    
    print("Starting evaluation...")
    model.load_state_dict(torch.load(os.path.join(results_dir, "best_model.pt")))
    model.eval()
    all_preds, all_labels = [], []
    test_loss = 0
    test_total = 0
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Calculate test loss
            loss = criterion(outputs.logits, labels)
            test_loss += loss.item() * labels.size(0)
            test_total += labels.size(0)
            
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    test_loss = test_loss / test_total
    test_accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    
    # Convert to original CEAP labels for reporting
    pred_ceap = [inv_label_map[i] for i in all_preds]
    true_ceap = [inv_label_map[i] for i in all_labels]
    
    print("Collected true label counts from evaluation:", pd.Series(all_labels).value_counts().sort_index())
    print("Collected predicted label counts from evaluation:", pd.Series(all_preds).value_counts().sort_index())
    
    # Generate classification report 
    report_dict = classification_report(true_ceap, pred_ceap, output_dict=True)
    report_str = classification_report(true_ceap, pred_ceap)
    
    # Save reports
    with open(os.path.join(results_dir, "classification_report.json"), "w") as f:
        json.dump(report_dict, f, indent=4)
    
    with open(os.path.join(results_dir, "classification_report.txt"), "w") as f:
        f.write(report_str)
    
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(os.path.join(results_dir, "classification_report_detailed.csv"))
    
    # Confusion matrix
    cm = confusion_matrix(true_ceap, pred_ceap)
    sorted_labels = [2, 3, 4, 5, 6, 9] 
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=sorted_labels, yticklabels=sorted_labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix\n{param_str}")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix.png"))
    plt.close()
    
    # ROC curve
    n_classes = len(label_map)
    y_true_bin = label_binarize(all_labels, classes=range(n_classes))
    
    # Get prediction scores (softmax probabilities)
    all_probs = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="ROC: Getting Probabilities", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1)
            all_probs.extend(probs.cpu().numpy())
    
    all_probs = np.array(all_probs)
    
    # Plot ROC and calculate AUC
    auc_dict = {}
    plt.figure(figsize=(10, 8))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        auc_dict[sorted_labels[i]] = roc_auc
        plt.plot(fpr, tpr, label=f"{sorted_labels[i]} (AUC = {roc_auc:.2f})")
    
    # Calculate macro and micro AUCs
    macro_roc_auc = roc_auc_score(y_true_bin, all_probs, average="macro")
    micro_roc_auc = roc_auc_score(y_true_bin, all_probs, average="micro")
    auc_dict["Macro AUC"] = macro_roc_auc
    auc_dict["Micro AUC"] = micro_roc_auc
    
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Multi-Class ROC Curve (One-vs-Rest)\n{param_str}")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "roc_curve_multiclass.png"))
    plt.close()
    
    # Save AUC scores and predictions
    auc_dict_str = {str(k): v for k, v in auc_dict.items()}
    pd.Series(auc_dict_str).sort_index().to_csv(os.path.join(results_dir, "roc_auc_scores.csv"))
    pd.DataFrame({"TrueLabel": true_ceap, "PredLabel": pred_ceap}).to_csv(os.path.join(results_dir, "predictions.csv"), index=False)
    
    # Save model and tokenizer
    model.save_pretrained(os.path.join(results_dir, "saved_model"))
    tokenizer.save_pretrained(os.path.join(results_dir, "saved_model"))
    
    # Store results for grid search summary
    result = {
        'n_unfrozen_layers': n_unfrozen_layers,
        'learning_rate': learning_rate,
        'weight_decay': weight_decay,
        'best_val_loss': best_val_loss,
        'best_val_accuracy': best_val_accuracy,
        'test_loss': test_loss,
        'test_accuracy': test_accuracy,
        'macro_auc': macro_roc_auc,
        'micro_auc': micro_roc_auc,
        'epochs_trained': len(train_losses),
        'final_lr': scheduler.get_last_lr()[0]
    }
    
    # Add per-class metrics
    sorted_labels_str = [str(label) for label in sorted_labels]
    for class_label in sorted_labels_str:
        if class_label in report_dict:
            result[f'class_{class_label}_precision'] = report_dict[class_label]['precision']
            result[f'class_{class_label}_recall'] = report_dict[class_label]['recall']
            result[f'class_{class_label}_f1'] = report_dict[class_label]['f1-score']
    
    # Add macro and weighted averages
    result['macro_precision'] = report_dict['macro avg']['precision']
    result['macro_recall'] = report_dict['macro avg']['recall']
    result['macro_f1'] = report_dict['macro avg']['f1-score']
    result['weighted_precision'] = report_dict['weighted avg']['precision']
    result['weighted_recall'] = report_dict['weighted avg']['recall']
    result['weighted_f1'] = report_dict['weighted avg']['f1-score']
    
    grid_search_results.append(result)
    
    # Save intermediate results after each combination
    results_df = pd.DataFrame(grid_search_results)
    results_df.to_csv(os.path.join(main_results_dir, "grid_search_results_intermediate.csv"), index=False)
    
    print(f"\nCompleted combination {combo_idx + 1}/{len(param_combinations)}")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Macro AUC: {macro_roc_auc:.4f}")
    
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

# Sort by validation loss (primary metric - lower is better)
results_df_sorted = results_df.sort_values('macro_f1', ascending=False)
results_df_sorted.to_csv(os.path.join(main_results_dir, "grid_search_results_sorted_by_macro_f1.csv"), index=False)

# Also sort by other metrics for comparison
results_df_sorted_test_loss = results_df.sort_values('test_loss', ascending=True)
results_df_sorted_test_loss.to_csv(os.path.join(main_results_dir, "grid_search_results_sorted_by_test_loss.csv"), index=False)

results_df_sorted_acc = results_df.sort_values('test_accuracy', ascending=False)
results_df_sorted_acc.to_csv(os.path.join(main_results_dir, "grid_search_results_sorted_by_test_accuracy.csv"), index=False)

results_df_sorted_macro_auc = results_df.sort_values('macro_auc', ascending=False)
results_df_sorted_macro_auc.to_csv(os.path.join(main_results_dir, "grid_search_results_sorted_by_macro_auc.csv"), index=False)

results_df_sorted_macro_f1 = results_df.sort_values('macro_f1', ascending=False)
results_df_sorted_macro_f1.to_csv(os.path.join(main_results_dir, "grid_search_results_sorted_by_macro_f1.csv"), index=False)

# Print top 10 results
print("\n" + "="*80)
print("TOP 10 PARAMETER COMBINATIONS (by Best Validation Loss):")
print("="*80)
print(results_df_sorted[['n_unfrozen_layers', 'learning_rate', 'weight_decay', 
                         'best_val_loss', 'test_loss', 'test_accuracy', 'macro_auc', 'macro_f1']].head(10))

# Create visualization of results
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: Unfrozen layers vs Best Validation Loss
ax = axes[0, 0]
for lr in param_grid['learning_rate']:
    df_subset = results_df[results_df['learning_rate'] == lr]
    for wd in param_grid['weight_decay']:
        df_subset_wd = df_subset[df_subset['weight_decay'] == wd]
        if len(df_subset_wd) > 0:
            ax.plot(df_subset_wd['n_unfrozen_layers'], df_subset_wd['best_val_loss'], 
                    marker='o', label=f'LR={lr}, WD={wd}', alpha=0.7)
ax.set_xlabel('Number of Unfrozen Layers')
ax.set_ylabel('Best Validation Loss')
ax.set_title('Unfrozen Layers vs Best Validation Loss')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(True, alpha=0.3)

# Plot 2: Learning rate vs Best Validation Loss
ax = axes[0, 1]
for wd in param_grid['weight_decay']:
    df_subset = results_df[results_df['weight_decay'] == wd]
    if len(df_subset) > 0:
        lr_loss_mean = df_subset.groupby('learning_rate')['best_val_loss'].mean()
        ax.plot(lr_loss_mean.index, lr_loss_mean.values, 
                marker='o', label=f'WD={wd}', alpha=0.7)
ax.set_xlabel('Learning Rate')
ax.set_ylabel('Best Validation Loss')
ax.set_title('Learning Rate vs Best Validation Loss')
ax.set_xscale('log')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Weight decay vs Best Validation Loss
ax = axes[1, 0]
wd_loss = results_df.groupby('weight_decay')['best_val_loss'].agg(['mean', 'std'])
x_positions = range(len(wd_loss.index))
ax.bar(x_positions, wd_loss['mean'], yerr=wd_loss['std'], capsize=5)
ax.set_xlabel('Weight Decay')
ax.set_ylabel('Best Validation Loss (mean ± std)')
ax.set_title('Weight Decay vs Best Validation Loss')
ax.set_xticks(x_positions)
ax.set_xticklabels(wd_loss.index)
ax.grid(True, alpha=0.3, axis='y')

# Plot 4: Heatmap of learning rate vs unfrozen layers
ax = axes[1, 1]
pivot_data = results_df.pivot_table(
    values='best_val_loss',
    index='n_unfrozen_layers',
    columns='learning_rate',
    aggfunc='mean'
)
sns.heatmap(pivot_data, annot=True, fmt='.3f', cmap='viridis_r', ax=ax)
ax.set_title('Mean Best Validation Loss Heatmap\n(Unfrozen Layers vs Learning Rate)')

plt.tight_layout()
plt.savefig(os.path.join(main_results_dir, "grid_search_analysis.png"), dpi=300)
plt.close()

# Save best parameters
best_params = results_df_sorted.iloc[0]
with open(os.path.join(main_results_dir, "best_parameters.json"), "w") as f:
    json.dump(best_params.to_dict(), f, indent=4)

print(f"\n{'='*80}")
print("GRID SEARCH COMPLETE!")
print(f"{'='*80}")
print(f"Best parameters (optimized for Macro F1):")
print(f"  Unfrozen layers: {best_params['n_unfrozen_layers']}")
print(f"  Learning rate: {best_params['learning_rate']}")
print(f"  Weight decay: {best_params['weight_decay']}")
print(f"  Best Val Loss: {best_params['best_val_loss']:.4f}")
print(f"  Test Loss: {best_params['test_loss']:.4f}")
print(f"  Test Accuracy: {best_params['test_accuracy']:.4f}")
print(f"  Macro AUC: {best_params['macro_auc']:.4f}")
print(f"  Macro F1: {best_params['macro_f1']:.4f}")
print(f"\nResults saved to: {main_results_dir}")

# Show comparisons with other metrics
print(f"\n{'='*20} COMPARISON WITH OTHER METRICS {'='*20}")

# Best by test loss
best_test_loss_params = results_df_sorted_test_loss.iloc[0]
print(f"Best Test Loss combination:")
print(f"  Parameters: unfrozen={best_test_loss_params['n_unfrozen_layers']}, lr={best_test_loss_params['learning_rate']}, wd={best_test_loss_params['weight_decay']}")
print(f"  Val Loss: {best_test_loss_params['best_val_loss']:.4f}, Test Loss: {best_test_loss_params['test_loss']:.4f}")

# Best by test accuracy
best_acc_params = results_df_sorted_acc.iloc[0]
print(f"\nBest Test Accuracy combination:")
print(f"  Parameters: unfrozen={best_acc_params['n_unfrozen_layers']}, lr={best_acc_params['learning_rate']}, wd={best_acc_params['weight_decay']}")
print(f"  Val Loss: {best_acc_params['best_val_loss']:.4f}, Test Accuracy: {best_acc_params['test_accuracy']:.4f}")

# Best by macro AUC
best_auc_params = results_df_sorted_macro_auc.iloc[0]
print(f"\nBest Macro AUC combination:")
print(f"  Parameters: unfrozen={best_auc_params['n_unfrozen_layers']}, lr={best_auc_params['learning_rate']}, wd={best_auc_params['weight_decay']}")
print(f"  Val Loss: {best_auc_params['best_val_loss']:.4f}, Macro AUC: {best_auc_params['macro_auc']:.4f}")

# Best by macro F1
best_f1_params = results_df_sorted_macro_f1.iloc[0]
print(f"\nBest Macro F1 combination:")
print(f"  Parameters: unfrozen={best_f1_params['n_unfrozen_layers']}, lr={best_f1_params['learning_rate']}, wd={best_f1_params['weight_decay']}")
print(f"  Val Loss: {best_f1_params['best_val_loss']:.4f}, Macro F1: {best_f1_params['macro_f1']:.4f}")

# Show rank of val-loss-optimized model in other rankings
val_loss_optimized_idx = results_df_sorted.index[0]
rank_in_test_loss = results_df_sorted_test_loss.index.get_loc(val_loss_optimized_idx) + 1
rank_in_test_acc = results_df_sorted_acc.index.get_loc(val_loss_optimized_idx) + 1
rank_in_macro_auc = results_df_sorted_macro_auc.index.get_loc(val_loss_optimized_idx) + 1
rank_in_macro_f1 = results_df_sorted_macro_f1.index.get_loc(val_loss_optimized_idx) + 1

print(f"\nVal-Loss-optimized model rankings in other metrics:")
print(f"  Test Loss ranking: #{rank_in_test_loss}")
print(f"  Test Accuracy ranking: #{rank_in_test_acc}")
print(f"  Macro AUC ranking: #{rank_in_macro_auc}")
print(f"  Macro F1 ranking: #{rank_in_macro_f1}")

print(f"\nGrid search completed successfully with {len(param_combinations)} parameter combinations tested!")