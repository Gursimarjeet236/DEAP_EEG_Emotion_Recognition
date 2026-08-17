########################################################################################
import sys
band="ALL BANDS"
overlap="Without Overlap"
order="5 Order Filter"
segmentation="7 Sec Segmentation"
sys.path.append(f"E:\\EEG.Analysis_Deap\\CODE\\Subjects_Grouped_Data\\{band}\\{order}\\{overlap}\\{segmentation}")
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import time
from sklearn.metrics import multilabel_confusion_matrix
import numpy as np
import optuna
import shutil
from Grouped_Data import grouping_data
from zipfile import ZipFile
import os
from Proposed_Tuned_Model.Proposed_TARDGCN_MODULE import TTARDGCN
from Proposed_Tuned_Model.Important_Functions import *
from Proposed_Tuned_Model.new_optuna_optimize import make_objective
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import warnings
warnings.filterwarnings("ignore")

# ------------------------------
# 1. Dataset and DataLoader
# ------------------------------
class DEAPDataset(Dataset):
    def __init__(self, eeg_path, label_path):
        self.eeg_data = eeg_path
        self.labels = label_path

    def __len__(self):
        return len(self.eeg_data)

    def __getitem__(self, idx):
        DATA = torch.tensor(self.eeg_data[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return DATA, y

# === SETUP OUTPUT FOLDERS ===
base_dir = "Results"
os.makedirs(base_dir, exist_ok=True)
sub_dirs = ["Accuracy_Curve", "Classification_Report", "Confusion_matrix",
            "Loss_Curve", "Prediction_Data/TEST_DATA", "Prediction_Data/TEST_LABELS", "ROC_Curve", "Trained_Model"]

for folder in sub_dirs:
    os.makedirs(os.path.join(base_dir, folder), exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tar_epochs = 30
gcn_epochs = 50
data,labels=grouping_data()
DATA=np.load(data,allow_pickle=True)
LABELS=np.load(labels,allow_pickle=True)

LABELS=dict(LABELS.item())
DATA=dict(DATA.item())
# Z-Score Normalization
for k in DATA:
    mean = DATA[k].mean(axis=(0, 1), keepdims=True)
    std = DATA[k].std(axis=(0, 1), keepdims=True)
    DATA[k] = (DATA[k] - mean) / (std + 1e-5)
num=1
fold_metrics=[]
for idx, keys in enumerate(DATA.keys()):
    X=DATA[keys]
    Y=LABELS[keys]
    # Convert multi-label to strings for stratification
    Y_strat = np.array([''.join(map(str, map(int, row))) for row in Y])
    # First: Train+Val vs Test
    x_train, x_test, y_train, y_test, Y_strat_temp, _ = train_test_split(
        X, Y, Y_strat, test_size=0.2, stratify=Y_strat, random_state=42
    )
    # Second: Train vs Val
    Y_strat_temp2 = np.array([''.join(map(str, map(int, row))) for row in y_train])
    X_train, X_test, Y_train, Y_test = train_test_split(
        x_train, y_train, test_size=0.2, stratify=Y_strat_temp2, random_state=42
    )
    np.save(os.path.join(base_dir, f"Prediction_Data/TEST_DATA/sub{idx+1}_Test_Data.npy"), x_test)
    np.save(os.path.join(base_dir, f"Prediction_Data/TEST_LABELS/sub{idx+1}_Test_Labels.npy"), y_test)
    # print(train_data.shape,train_labels.shape)
    label_freq = Y_train.mean(axis=0)
    class_weights = 1.0 / (label_freq + 1e-5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(class_weights).to(device))
    train_dataset = DEAPDataset(X_train,Y_train)
    test_dataset=DEAPDataset(X_test,Y_test)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True,pin_memory=True)
    test_loader=DataLoader(test_dataset,batch_size=32,shuffle=False,pin_memory=True)

    optuna_context = {
    'train_loader': train_loader,
    'test_loader': test_loader,
    'criterion': criterion,
    'device': device
    }
    study= optuna.create_study(direction="maximize")  # use "maximize" if optimizing accuracy
    study.optimize(make_objective(optuna_context), n_trials=30,n_jobs=1)  # Number of trials

    best_params = study.best_trial.params
    print(best_params)
    model = TTARDGCN(
        in_channels=129,
        hidden_dim=best_params['hidden_dim'],
        gcn_out=4,
        cheb_k=best_params['cheb_k'],
        dropout_tar2=best_params['dropout_tar2'],
        dropout_tar1=best_params['dropout_tar1'],
        dropout_gcn=best_params['dropout_gcn'],
        gate_type=best_params['gate_type'],
        bottleneck_depth=best_params['bottleneck_depth'],
        nhead=best_params['nhead'],
        pooling_strategy=best_params['pooling_strategy'],
        attn_dropout=best_params['attn_dropout'],
        ffn_expand_ratio=best_params['ffn_expand_ratio']
    ).to(device)
    # print(save_model_summary(model, input_size=(1, 9, 9, 129), device=device))
    tar_optimizer = torch.optim.Adam(model.tar.parameters(), lr=best_params['tar_lr'], weight_decay=1e-4)
    gcn_optimizer = torch.optim.Adam([
        {'params': model.tar.parameters(), 'lr': best_params['tar_lr']},
        {'params': model.gcn.parameters(), 'lr': best_params['gcn_lr']}
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(gcn_optimizer, step_size=10, gamma=best_params['gamma'])

    # Only TAR block is being trained here
    for param in model.gcn.parameters():
        param.requires_grad = False
    for param in model.tar.parameters():
        param.requires_grad = True
    start_train_time = time.time()
    for epoch in range(tar_epochs):
        loss = train_tar_stage(model, train_loader, tar_optimizer, criterion,device=device,alpha=best_params['alpha'],beta=best_params['beta'],temperature=best_params['temp'])
        print(f"[Stage 1 - TAR] Epoch {epoch+1}/{tar_epochs} - Loss: {loss:.4f}")

    for param in model.tar.parameters():
        param.requires_grad = False
    for param in model.gcn.parameters():
        param.requires_grad = True

    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    best_loss = float('inf')
    start_test_time = time.time()
    for epoch in range(gcn_epochs):
        train_loss, train_acc = train_gcn_stage(model, train_loader, gcn_optimizer, criterion, device=device)
        val_loss,_, val_acc,_,_,_ = evaluate(model, test_loader, criterion, device=device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        print(f"[Stage 2 - GCN] Epoch {epoch+1}/{gcn_epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Train Acc: {train_acc:.4f} - Val Acc: {val_acc:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
    torch.save(model.state_dict(), os.path.join(base_dir, f"Trained_Model/tardgcn_InstraSub{num}_model.pth"))
    end_train_time = time.time()
    train_time = end_train_time - start_train_time
    end_test_time = time.time()
    test_time = end_test_time - start_test_time
    _,_,_,preds,labels,raw_probs=evaluate(model, test_loader, criterion, device=device)
    thresholds = find_best_thresholds(labels, raw_probs)
    preds = (raw_probs >= thresholds).astype(int)  # apply tuned thresholds
    vad_labels = ["Valence", "Arousal", "Dominance","Liking"]
    Accuracy = (preds == labels).mean()
    print(f"\n✅ Final Test Accuracy : {Accuracy:.4f}")
    print(f"CLASSIFICATION REPORT FOR SUB{num}")
    report_df = Classification_Report(labels, preds, label_names=vad_labels)
    save_classification_report_as_image(report_df, save_path=os.path.join(base_dir, f"Classification_Report/Classification_Report_sub{num}.png"))
    print(report_df)
    plot_conf_matrix_multilabel(preds, labels,path=os.path.join(base_dir, f"Confusion_matrix/Confusion_Matrix_sub{num}.png"),title=f"SUBJECT {num}",ticks_font=14,labels_font=20,annot_size=22,color="plasma")

    #ROC Curve
    plt.figure(figsize=(8, 6))

    for i in range(len(vad_labels)):
        fpr, tpr, _ = roc_curve(labels[:, i], preds[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{vad_labels[i]} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')  # Random chance line
    plt.title(f"SUBJECT {num}",fontsize=24)
    plt.xlabel("False Positive Rate",fontsize=24)
    plt.ylabel("True Positive Rate",fontsize=24)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.legend(loc="lower right",fontsize=14)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, f"ROC_Curve/ROC_CURVE_sub{num}.png"))
    plt.show()

    # Plotting Loss and Accuracy Curves
    plt.figure(figsize=(12, 5))
    plt.plot(train_losses, label='Train Loss',color="red")
    plt.plot(val_losses, label='Val Loss',color="blue")
    plt.title(f"SUBJECT {num}",fontsize=24)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.xlabel('No. of Epochs',fontsize=24)
    plt.ylabel('Model Loss',fontsize=24)
    plt.legend(fontsize=20)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, f"Loss_Curve/Loss_Curve_sub{num}.png"))
    plt.show()
    plt.close()

    plt.plot(train_accuracies, label='Train Acc',color="red")
    plt.plot(val_accuracies, label='Val Acc',color="blue")
    plt.title(f"SUBJECT {num}",fontsize=24)
    plt.xlabel('No. of Epochs',fontsize=24)
    plt.ylabel('Model Accuracy(%)',fontsize=24)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.legend(fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, f"Accuracy_Curve/Accuracy_Curve_sub{num}.png"))
    plt.show()
    plt.close()

    num=num+1
    # Compute metrics
    acc = accuracy_score(labels.flatten(), preds.flatten()) * 100
    f1 = f1_score(labels.flatten(), preds.flatten(), average='macro')
    recall = recall_score(labels.flatten(), preds.flatten(), average='macro')  # Sensitivity
    precision = precision_score(labels.flatten(), preds.flatten(), average='macro')
    val_loss_avg = np.mean(val_losses)
    kappa = cohen_kappa_score(labels.flatten(), preds.flatten())
    
    # Compute specificity for each label and average
    mcm = multilabel_confusion_matrix(labels, preds)
    specificities = []
    for cm in mcm:
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp + 1e-6)
        specificities.append(specificity)
    specificity = np.mean(specificities)


    # Save the metrics
    fold_metrics.append({
    "Subject": f"S{idx+1:02d}",
    "Accuracy": round(acc, 2),
    "Loss": round(val_loss_avg, 4),
    "Precision": round(precision, 2),
    "Recall (Sensitivity)": round(recall, 2),
    "Specificity": round(specificity, 2),
    "F1-Score": round(f1, 2),
    "Kappa": round(kappa, 2),
    "Train Time (s)": round(train_time, 2),
    "Test Time (s)": round(test_time, 2)
    })

df_metrics = pd.DataFrame(fold_metrics)

# Calculate mean and std (excluding 'Subject' column)
metric_cols = df_metrics.columns.drop("Subject")
mean_row = df_metrics[metric_cols].mean()
std_row = df_metrics[metric_cols].std()

mean_row["Subject"] = "Mean"
std_row["Subject"] = "Std"

df_metrics = pd.concat([df_metrics, pd.DataFrame([mean_row, std_row])], ignore_index=True)
df_metrics[metric_cols] = df_metrics[metric_cols].round(2)

# Print it
print(df_metrics.to_string(index=False))
# === Save the final subject-wise classification table ===

subject_results_dir = os.path.join(base_dir, "Subject_Wise_Classification")
os.makedirs(subject_results_dir, exist_ok=True)
df_metrics.to_csv(os.path.join(subject_results_dir, "Subject_Metrics_Table.csv"), index=False)

# === ZIP everything and delete the original folders ===
zip_filename = "Results.zip"

with ZipFile(zip_filename, 'w') as zipf:
    for foldername, subfolders, filenames in os.walk(base_dir):
        for filename in filenames:
            filepath = os.path.join(foldername, filename)
            arcname = os.path.relpath(filepath, base_dir)
            zipf.write(filepath, arcname=arcname)

# Delete the original folder after zipping
shutil.rmtree(base_dir)
# === Show download link in Kaggle ===
from IPython.display import FileLink, display
print("\n📥 Click below to download your results ZIP file:")
display(FileLink(zip_filename))