"""
text_pathoanatomical_transferLearning_layerUnfreezing.py

Fine-tunes Bio_ClinicalBERT to classify free-text VDUS report sections for
a single venous territory's pathophysiology (reflux / occlusion / both /
standard / unable to classify). This script trains a SINGLE configuration of the layer-unfreezing sweep
described in the thesis methods. The number of unfrozen layers is set via
`n_unfrozen_layers` below (example: 5).

The territory is set via the VESSEL environment variable (default "GSV");
the same script was reused for each of the four venous territories (GSV,
SSV, Deep, Perf) feeding the multimodal fusion model by changing this one
setting.

Inputs:  PROJECT_ROOT/Data/anatomical_train.csv, anatomical_test.csv
Outputs: trained model, classification report, confusion matrix, ROC curves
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
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import random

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
# This script trains ONE configuration (n_unfrozen_layers, set below) of the
# text-based (ClinicalBERT) pathophysiology classifier for a single venous
# territory. Set VESSEL to the territory being trained: "GSV", "SSV", "Deep",
# or "Perf".
VESSEL = os.environ.get("VESSEL", "GSV")
PATHOLOGY_COLUMN = f"{VESSEL} path"

# 2. Load and preprocess data
df = pd.read_csv(os.path.join(PROJECT_ROOT, "Data", "anatomical_train.csv"))
test_df = pd.read_csv(os.path.join(PROJECT_ROOT, "Data", "anatomical_test.csv"))

df[PATHOLOGY_COLUMN] = df[PATHOLOGY_COLUMN].fillna("Unable to classify")
test_df[PATHOLOGY_COLUMN] = test_df[PATHOLOGY_COLUMN].fillna("Unable to classify")

# 3. Encode labels
label_map = {
    "R": 0,                   # Reflux
    "O": 1,                   # Occlusion
    "B": 2,                   # Both
    "S": 3,                   # Standard
    "Unable to classify": 4  # NA/missing
}
df['label'] = df[PATHOLOGY_COLUMN].map(label_map)
test_df['label'] = test_df[PATHOLOGY_COLUMN].map(label_map)

# Now stratified train/val split 
train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

# Keep relevant columns and cast types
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
# Defines a custom class `ClinicalDataset` that inherits from `torch.utils.data.Dataset`. This lets you feed tokenized data into a PyTorch model in batches.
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

print(f"Test set true label counts:\n{test_df['label'].value_counts().sort_index()}")
print(f"Test set size: {len(test_ds)}")

# Output dir
script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
results_dir = f"../Results/{script_name}_{timestamp}"
os.makedirs(results_dir, exist_ok=True)

# 6. Define model 
# Compute class weights
class_weights = compute_class_weight(class_weight='balanced',
                                     classes=np.unique(train_df['label']),
                                     y=train_df['label'])

# Convert to tensor for PyTorch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

num_labels = len(label_map)
model = AutoModelForSequenceClassification.from_pretrained("emilyalsentzer/Bio_ClinicalBERT", num_labels=num_labels)
model.to(device)


# Transfer learning setup
n_unfrozen_layers = 5  # Example value; sweep 0-12 across the full unfreezing schedule

# Unfreeze top n layers of the model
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

optimizer = optim.AdamW(model.parameters(), lr=2e-5)
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

# Early stopping parameters
best_val_loss = float('inf')
patience = 5           
epochs_no_improve = 0
early_stop = False
n_epochs = 50    

# Scheduler setup
num_training_steps = len(train_loader) * n_epochs
num_warmup_steps = int(0.1 * num_training_steps)  # 10% warmup

from transformers import get_scheduler
scheduler = get_scheduler(
    name="linear",
    optimizer=optimizer,
    num_warmup_steps=num_warmup_steps,
    num_training_steps=num_training_steps
)

# 7. Training 
# Track losses
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

# Training
print("Starting training...")
for epoch in range(n_epochs):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for batch in tqdm(train_loader, desc="Training", leave=False):
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(outputs.logits, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        print(f"Learning rate: {scheduler.get_last_lr()[0]:.6f}")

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

    val_acc = val_correct / val_total
    val_losses.append(val_loss / val_total)
    val_accuracies.append(val_acc)
    print(f"Epoch {epoch+1}: Train Loss={total_loss:.4f}, Val Loss={val_loss:.4f}, Train Accuracy={train_acc:.4f}, Val Accuracy={val_acc:.4f}")

    # Early stopping check
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        # Optional: Save best model
        torch.save(model.state_dict(), os.path.join(results_dir, "best_model.pt"))
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break


# Save loss log and plot
loss_df = pd.DataFrame({
    "epoch": list(range(1, len(train_losses) + 1)),
    "train_loss": train_losses,
    "val_loss": val_losses,
    "train_accuracy": train_accuracies,
    "val_accuracy": val_accuracies
})
loss_df.to_csv(os.path.join(results_dir, "losses.csv"), index=False)

plt.figure()
plt.plot(loss_df["epoch"], loss_df["train_loss"], label="Train Loss")
plt.plot(loss_df["epoch"], loss_df["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.savefig(os.path.join(results_dir, "loss_curve.png"))

plt.figure()
plt.plot(loss_df["epoch"], loss_df["train_accuracy"], label="Train Accuracy")
plt.plot(loss_df["epoch"], loss_df["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.savefig(os.path.join(results_dir, "accuracy_curve.png"))

# 8. Model evaluation
print("Starting evaluation...")
model.load_state_dict(torch.load(os.path.join(results_dir, "best_model.pt")))
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for batch in tqdm(test_loader, desc="Evaluating", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = torch.argmax(outputs.logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# 9. Save evaluation metrics
inv_label_map = {v: k for k, v in label_map.items()}
class_labels = [inv_label_map[i] for i in range(len(label_map))]
n_classes = len(label_map)
pred_ceap = [inv_label_map[i] for i in all_preds]
true_ceap = [inv_label_map[i] for i in all_labels]

print("Collected true label counts from evaluation:", pd.Series(all_labels).value_counts().sort_index())
print("Collected predicted label counts from evaluation:", pd.Series(all_preds).value_counts().sort_index())

# Generate report 
report_dict = report_dict = classification_report(true_ceap, pred_ceap, labels=class_labels, output_dict=True)
report_str = classification_report(true_ceap, pred_ceap)

# Save JSON
with open(os.path.join(results_dir, "classification_report.json"), "w") as f:
    json.dump(report_dict, f, indent=4)

# Save TXT
with open(os.path.join(results_dir, "classification_report.txt"), "w") as f:
    f.write(report_str)

# Save CSV
report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv(os.path.join(results_dir, "classification_report_detailed.csv"))

# Confusion matrix
cm = confusion_matrix(true_ceap, pred_ceap, labels=class_labels)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "confusion_matrix.png"))


# ROC curve
# binarize labels for multi-class ROC
y_true_bin = label_binarize(all_labels, classes=range(n_classes))

# get prediction scores (softmax probabilities)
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

# plot ROC and calculate AUC
auc_dict = {}
plt.figure(figsize=(10, 8))
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], all_probs[:, i])
    roc_auc = auc(fpr, tpr)
    auc_dict[class_labels[i]] = roc_auc
    plt.plot(fpr, tpr, label=f"{class_labels[i]} (AUC = {roc_auc:.2f})")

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
plt.title("Multi-Class ROC Curve (One-vs-Rest)")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "roc_curve_multiclass.png"))

# Save AUC scores
pd.Series(auc_dict).sort_index().to_csv(os.path.join(results_dir, "roc_auc_scores.csv"))

# Save predictions and model
pd.DataFrame({"TrueLabel": true_ceap, "PredLabel": pred_ceap}).to_csv(os.path.join(results_dir, "predictions.csv"), index=False)
model.save_pretrained(os.path.join(results_dir, "saved_model"))
tokenizer.save_pretrained(os.path.join(results_dir, "saved_model"))
