import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchinfo import summary
from io import StringIO
import sys
import os
from Proposed_TARDGCN_MODULE import compute_adjacency,contextual_loss
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
import seaborn as sns
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.metrics import cohen_kappa_score
import warnings
warnings.filterwarnings("ignore")

def save_model_summary(model, input_size, save_path=None, device='cuda'):
    """
    Generates a summary of the model.

    Args:
        model (nn.Module): The PyTorch model.
        input_size (tuple): Input size to the model (e.g., (1, 9, 9, 129)).
        save_path (str): If provided, saves the summary to this path.
        device (str): 'cuda' or 'cpu'. Model should be on the same device.

    Returns:
        str: Model summary as string.
    """
    model = model.to(device)
    dummy_input = torch.randn(input_size).to(device)
    model(dummy_input)  # Run forward once to initialize lazy layers if any

    buffer = StringIO()
    sys.stdout = buffer
    summary(model, input_size=input_size, verbose=2, col_names=["input_size", "output_size", "num_params"])
    sys.stdout = sys.__stdout__

    summary_str = buffer.getvalue()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            f.write(summary_str)

    return summary_str

def find_best_thresholds(y_true, y_probs):
    best_thresh = []
    for i in range(y_true.shape[1]):
        best_f1 = 0
        best_t = 0.5
        for t in np.arange(0.1, 0.9, 0.01):
            y_pred = (y_probs[:, i] >= t).astype(int)
            f1 = f1_score(y_true[:, i], y_pred)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        best_thresh.append(best_t)
    return best_thresh

def Classification_Report(y_true, y_pred, label_names):
    results = []

    for i, label_name in enumerate(label_names):
        y_t = y_true[:, i]
        y_p = y_pred[:, i]

        cm = confusion_matrix(y_t, y_p, labels=[0, 1])
        if cm.shape != (2, 2):
            TP = cm[0, 0] if y_t[0] == 1 else 0
            FP = FN = TN = 0
        else:
            TN, FP = cm[0]
            FN, TP = cm[1]

        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        precision = precision_score(y_t, y_p, zero_division=0)
        recall = recall_score(y_t, y_p, zero_division=0)
        f1 = f1_score(y_t, y_p, zero_division=0)
        acc = accuracy_score(y_t, y_p)
        kappa = cohen_kappa_score(y_t, y_p)

        results.append({
            'Label': label_name,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Specificity': specificity,
            'Sensitivity': sensitivity,
            'Accuracy': acc,
            'Kappa': kappa
        })

    df = pd.DataFrame(results)
    
    # Compute and append mean row
    mean_values = df.drop(columns=["Label"]).mean()
    mean_row = pd.Series(['Mean'] + list(mean_values), index=df.columns)
    mean_values = df.drop(columns=["Label"]).mean()
    mean_row = pd.DataFrame([["Mean"] + list(mean_values)], columns=df.columns)
    df = pd.concat([df, mean_row], ignore_index=True)

    return df.round(3)


def save_classification_report_as_image(df, save_path):
    fig, ax = plt.subplots(figsize=(10, len(df)*0.5 + 1))  # auto-scale height
    ax.axis('off')
    
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc='center',
        cellLoc='center',
        colLoc='center'
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2)  # scale table size
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    
# Assuming `all_preds` and `all_targets` are of shape (N, 4)
# after collecting from validation/evaluation loop
def plot_conf_matrix_multilabel(preds, labels,path, title,color="YlOrBr",ticks_font=12,labels_font=16,annot_size=20):
    # Transpose to get shape (4, N), then flatten
    preds_flat = preds.T.flatten()
    labels_flat = labels.T.flatten()

    # Create label types: 0 for V, 1 for A, 2 for D, 3 for L
    label_types = np.tile(np.arange(preds.shape[1]), preds.shape[0])

    # Remap incorrect predictions to wrong class index
    # So the diagonal shows correct and off-diagonal shows misclassification
    encoded_preds = np.where(preds_flat == labels_flat, label_types, (label_types + 1) % preds.shape[1])

    # Build confusion matrix
    conf_matrix = confusion_matrix(
        label_types,
        encoded_preds,
        normalize='true'
    )

    # Plot
    plt.figure(figsize=(6, 5))
    # sns.heatmap(conf_matrix, annot=True, cmap="Blues", xticklabels=['Valence', 'Arousal', 'Dominance', 'Liking'], yticklabels=['Valence', 'Arousal', 'Dominance', 'Liking'])
    ax = sns.heatmap(
        conf_matrix,
        annot=True,
        cmap=color,
        xticklabels=['Valence', 'Arousal', 'Dominance', 'Liking'],
        yticklabels=['Valence', 'Arousal', 'Dominance', 'Liking'],
        annot_kws={"size": annot_size}
    )
    
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=ticks_font)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=ticks_font)
    plt.xlabel("Predicted Value",fontsize=labels_font)
    plt.ylabel("True Value",fontsize=labels_font)
    plt.title(title,fontsize=labels_font)
    plt.tight_layout()
    plt.savefig(path)
    plt.show()
    plt.close()

def evaluate(model, dataloader, criterion, device='cuda'):
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(x_batch)  # uses TAR + adjacency + laplacians + GCN internally
            predictions = torch.clamp(predictions, -30, 30)  # optional for stability

            loss = criterion(predictions, y_batch)
            total_loss += loss.item()

            probs = torch.sigmoid(predictions).cpu().numpy()  # get probabilities for ROC/AUC etc.
            preds = (probs > 0.5).astype(float)
            targets = y_batch.cpu().numpy()

            all_probs.append(probs)
            all_preds.append(preds)
            all_targets.append(targets)

    # Combine all batches into full arrays
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    all_probs = np.vstack(all_probs)

    accuracy = accuracy_score(all_targets, all_preds)
    label_accuracy = (all_preds == all_targets).mean(axis=0).mean()

    return total_loss / len(dataloader), accuracy, label_accuracy, all_preds, all_targets, all_probs


def train_tar_stage(model, dataloader, optimizer, criterion, alpha=1.0, beta=0.001, device='cuda',temperature=0.3):
    model.train()
    total_loss = 0.0
    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        embeddings = model.tar(x_batch)
        pooling = embeddings.mean(dim=1)
        # predictions = model.tar_classifier(pooling)
        outputs = [cls(pooling).squeeze(1) for cls in model.tar_classifier]
        predictions = torch.stack(outputs, dim=1)
        # print(predictions.shape,y_batch.shape)
        cls_loss = criterion(predictions, y_batch)
        ctx_loss = contextual_loss(embeddings,temperature)

        loss = alpha * cls_loss + beta * ctx_loss
        if torch.isnan(loss) or torch.isinf(loss):
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)

def train_gcn_stage(model, dataloader, optimizer, criterion, device='cuda'):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        predictions = model(x_batch)  # full forward pass, includes TAR + Laplacians + GCN

        predictions = torch.clamp(predictions, -30, 30)  # stability clamp
        loss = criterion(predictions, y_batch)

        if torch.isnan(loss) or torch.isinf(loss):
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

        # Prediction post-processing
        preds = (torch.sigmoid(predictions) > 0.5).float().cpu().numpy()
        targets = y_batch.cpu().numpy()
        all_preds.append(preds)
        all_targets.append(targets)

    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    label_accuracy = (all_preds == all_targets).mean(axis=0).mean()
    
    return total_loss / len(dataloader), label_accuracy