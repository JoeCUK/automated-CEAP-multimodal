"""
diagram_pathoanatomical_transferLearning_layerUnfreezing.py

Fine-tunes a MobileNetV3-Large model (pretrained on ImageNet) to classify
hand-drawn anatomical diagrams for a single venous territory's pathophysiology
(reflux / occlusion / both / standard / unable to classify). This script trains a SINGLE configuration of the layer-unfreezing sweep
described in the thesis methods (17 stages for MobileNetV3, from
classification-head-only to all 16 convolutional blocks trainable). The
number of unfrozen blocks is set via `n_unfrozen_layers` below (example: 5).

The territory is set via the VESSEL environment variable (default "GSV");
the same script was reused for each of the four venous territories (GSV,
SSV, Deep, Perf) feeding the multimodal fusion model by changing this one
setting.

Inputs:  PROJECT_ROOT/Data/anatomical_train.csv, anatomical_test.csv
         PROJECT_ROOT/Data/Image Data/<id>_page_1/<id>_L_fixed.jpg
Outputs: trained model, classification report, confusion matrix, ROC curves
"""

# -----------------------------
# Import necessary libraries
# -----------------------------

import os
import sys
import datetime
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torch.optim.lr_scheduler import StepLR
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
import json
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# -----------------------------
# 2. Setup
# -----------------------------

# Check if GPU available (if using HPC)
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Device Count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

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
# diagram-based (image) pathophysiology classifier for a single venous
# territory. Set VESSEL to the territory being trained: "GSV", "SSV", "Deep",
# or "Perf".
VESSEL = os.environ.get("VESSEL", "GSV")
PATHOLOGY_COLUMN = f"{VESSEL} path (diagram)"

# Path configuration
project_root = PROJECT_ROOT

# Data Paths
image_data_dir = os.path.join(project_root, "Data", "Image Data")
train_csv = os.path.join(project_root, "Data", "anatomical_train.csv")
test_csv = os.path.join(project_root, "Data", "anatomical_test.csv")

# Output Directory
script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
results_dir = os.path.join(project_root, "Results", f"{script_name}_{timestamp}")
os.makedirs(results_dir, exist_ok=True)

# -----------------------------
# 3. Load data and preprocess data
# -----------------------------

df = pd.read_csv(train_csv)
test_df = pd.read_csv(test_csv)

# Fill missing values in the correct column
df[PATHOLOGY_COLUMN] = df[PATHOLOGY_COLUMN].fillna("Unable to classify")
test_df[PATHOLOGY_COLUMN] = test_df[PATHOLOGY_COLUMN].fillna("Unable to classify")

# Map labels to integers using the correct column
label_map = {
    "R": 0,
    "O": 1,
    "B": 2,
    "S": 3,
    "Unable to classify": 4
}

df['label'] = df[PATHOLOGY_COLUMN].map(label_map)
test_df['label'] = test_df[PATHOLOGY_COLUMN].map(label_map)

# Train/Val Split with stratification
train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

# Reset index for train and validation dataframes
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

# -----------------------------
# 4. Define Custom PyTorch Dataset Class
# -----------------------------

class DuplexImageDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        pseudo = str(row['Pseudo linkage']).zfill(3)
        img_name = f"{pseudo}_L_fixed.jpg"
        img_path = os.path.join(self.image_dir, f"{pseudo}_page_1", img_name)

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        label = int(row['label'])
        return image, label

# -----------------------------
# 5. Transforms
# -----------------------------

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------
# 6. Data Loaders
# -----------------------------

# Dataset Instantiation
train_ds = DuplexImageDataset(train_df, image_data_dir, transform=train_transform)
val_ds = DuplexImageDataset(val_df, image_data_dir, transform=val_transform)
test_ds = DuplexImageDataset(test_df, image_data_dir, transform=val_transform)

# Create DataLoaders
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

print(f"Train set size: {len(train_ds)}")
print(f"Validation set size: {len(val_ds)}")
print(f"Test set size: {len(test_ds)}")


# -----------------------------
# 7. Model Setup
# -----------------------------

num_classes = len(label_map)

# Load pretrained MobileNetV3-Large from torchvision (trained on ImageNet)
model = models.mobilenet_v3_large(pretrained=True)
for param in model.features.parameters():
    param.requires_grad = False 

# Replace the final classification head with a new one for our task
# The original classifier is:
# Sequential(
#   (0): Linear(in_features=960, out_features=1280, bias=True)
#   (1): Hardswish()
#   (2): Dropout(p=0.2, inplace=True)
#   (3): Linear(in_features=1280, out_features=1000, bias=True)  <--- original output layer (ImageNet classes)
# )
model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

# Move to GPU if available
model = model.to(device)

# Transfer learning set up
def unfreeze_top_n_mobilenet_layers(model, n):
    # Freeze all features
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Unfreeze top-n layers
    if n > 0:
        for layer in list(model.features.children())[-n:]:
            for param in layer.parameters():
                param.requires_grad = True

    # Always unfreeze classifier
    for param in model.classifier.parameters():
        param.requires_grad = True

n_unfrozen_layers = 5  # Example value; sweep 0-17 across the full unfreezing schedule
unfreeze_top_n_mobilenet_layers(model, n_unfrozen_layers)


# Compute class weights for imbalance
class_weights = compute_class_weight('balanced', classes=np.unique(train_df['label']), y=train_df['label'])
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

# Define loss function with class weights
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

# Optimizer: only pass trainable parameters 
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-4)

# Learning rate scheduler to reduce LR by half every 5 epochs
scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

# -----------------------------
# 8. Training Loop
# -----------------------------

best_val_loss = float('inf')
patience = 5
epochs_no_improve = 0
n_epochs = 50

train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []

for epoch in range(n_epochs):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for images, labels in tqdm(train_loader, desc=f"Training Epoch {epoch+1}"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_losses.append(total_loss / total)
    train_accuracies.append(correct / total)

    # -----------------------------
    # Validation
    # -----------------------------
    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * labels.size(0)
            preds = torch.argmax(outputs, dim=1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_losses.append(val_loss / val_total)
    val_accuracies.append(val_correct / val_total)

    print(f"Epoch {epoch+1}: "
          f"Train Loss={train_losses[-1]:.4f}, "
          f"Val Loss={val_losses[-1]:.4f}, "
          f"Train Acc={train_accuracies[-1]:.4f}, "
          f"Val Acc={val_accuracies[-1]:.4f}")

    # -----------------------------
    # Early Stopping Check
    # -----------------------------
    if val_losses[-1] < best_val_loss:
        best_val_loss = val_losses[-1]
        epochs_no_improve = 0
        torch.save(model.state_dict(), os.path.join(results_dir, "best_model.pt"))
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break
        # -----------------------------
    # Early Stopping Check
    # -----------------------------
    if val_losses[-1] < best_val_loss:
        best_val_loss = val_losses[-1]
        epochs_no_improve = 0
        torch.save(model.state_dict(), os.path.join(results_dir, "best_model.pt"))
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break
    # Step the scheduler
    scheduler.step()

# Save training history
history_df = pd.DataFrame({
    'epoch': range(1, len(train_losses) + 1),
    'train_loss': train_losses,
    'val_loss': val_losses,
    'train_accuracy': train_accuracies,
    'val_accuracy': val_accuracies
})
history_df.to_csv(os.path.join(results_dir, "training_log.csv"), index=False)

# Save Training Curves
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "loss_curve.png"))

plt.figure()
plt.plot(train_accuracies, label="Train Accuracy")
plt.plot(val_accuracies, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "accuracy_curve.png"))

# -----------------------------
# 9. Evaluation on Test Set
# -----------------------------

# Load the best model
model.load_state_dict(torch.load(os.path.join(results_dir, "best_model.pt")))
model.eval()

all_preds, all_labels = [], []
all_probs = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Evaluating on Test Set"):
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(probs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

# -----------------------------
# Prepare Evaluation Outputs
# -----------------------------

inv_label_map = {v: k for k, v in label_map.items()}
class_labels = [inv_label_map[i] for i in range(len(label_map))]
n_classes = len(label_map)

# True and Predicted labels in CEAP format
true_ceap = [inv_label_map[i] for i in all_labels]
pred_ceap = [inv_label_map[i] for i in all_preds]

# -----------------------------
# Classification Report
# -----------------------------

report_dict = classification_report(true_ceap, pred_ceap, labels=class_labels, output_dict=True)
report_str = classification_report(true_ceap, pred_ceap, labels=class_labels)
print(report_str)

# Save classification report in JSON, TXT, CSV
with open(os.path.join(results_dir, "classification_report.json"), "w") as f:
    json.dump(report_dict, f, indent=4)

with open(os.path.join(results_dir, "classification_report.txt"), "w") as f:
    f.write(report_str)

report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv(os.path.join(results_dir, "classification_report_detailed.csv"))

# -----------------------------
# Confusion Matrix
# -----------------------------

cm = confusion_matrix(true_ceap, pred_ceap, labels=class_labels)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "confusion_matrix.png"))

# -----------------------------
# ROC Curve & AUC Scores
# -----------------------------

# Binarize true labels for ROC
y_true_bin = label_binarize(all_labels, classes=range(n_classes))
all_probs = np.array(all_probs)

auc_dict = {}
plt.figure(figsize=(10, 8))
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], all_probs[:, i])
    roc_auc = auc(fpr, tpr)
    auc_dict[class_labels[i]] = roc_auc
    plt.plot(fpr, tpr, label=f"{class_labels[i]} (AUC = {roc_auc:.2f})")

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

# Save AUC scores as CSV
pd.Series(auc_dict).sort_index().to_csv(os.path.join(results_dir, "roc_auc_scores.csv"))

# -----------------------------
# Save Predictions
# -----------------------------

pd.DataFrame({
    "TrueLabel": true_ceap,
    "PredLabel": pred_ceap
}).to_csv(os.path.join(results_dir, "predictions.csv"), index=False)

# -----------------------------
# Save Model (PyTorch native)
# -----------------------------
torch.save(model.state_dict(), os.path.join(results_dir, "saved_model.pt"))





