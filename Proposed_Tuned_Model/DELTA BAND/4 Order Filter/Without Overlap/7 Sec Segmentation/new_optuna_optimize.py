from Proposed_Tuned_Model.Proposed_TARDGCN_MODULE import TTARDGCN
import optuna
from Important_Functions import *
import torch

def objective(trial, train_model):
    # === Sample Hyperparameters ===
    hidden_dim     = trial.suggest_categorical('hidden_dim', [64, 96,128])
    nhead          = trial.suggest_categorical('nhead', [2, 4,6,8])
    if hidden_dim % nhead != 0:
        raise optuna.exceptions.TrialPruned()
    dropout_tar1   = trial.suggest_float('dropout_tar1', 0.1, 0.5, step=0.2)
    dropout_tar2   = trial.suggest_float('dropout_tar2', 0.2, 0.6, step=0.2)
    gate_type      = trial.suggest_categorical('gate_type', ["sigmoid","tanh","swish"])
    bottleneck_depth= trial.suggest_int('bottleneck_depth', 1,3)
    dropout_gcn    = trial.suggest_float('dropout_gcn', 0.2, 0.4, step=0.1)
    pooling_strategy= trial.suggest_categorical('pooling_strategy', ["max","avg","none"])
    cheb_k         = trial.suggest_int('cheb_k', 2, 4)
    alpha          = trial.suggest_float('alpha', 0.5, 1.0, step=0.1)
    beta           = trial.suggest_float('beta', 1e-3, 1e-2, step=1e-3) 
    temp           = trial.suggest_categorical('temp', [0.3,0.5, 0.7])
    tar_lr         = trial.suggest_categorical('tar_lr', [1e-3, 5e-4, 3e-4])
    gcn_lr         = trial.suggest_categorical('gcn_lr', [3e-4, 2e-4, 1e-4])
    gamma          = trial.suggest_float("gamma", 0.85, 0.98,step=0.01)
    attn_dropout   = trial.suggest_float('attn_dropout',0.0,0.3) 
    ffn_expand_ratio = trial.suggest_categorical('ffn_expand_ratio',[2,4,6])

    # === Model ===
    model = TTARDGCN(
        in_channels=129,
        hidden_dim=hidden_dim,
        gcn_out=4,
        cheb_k=cheb_k,
        nhead=nhead,
        dropout_gcn=dropout_gcn,
        dropout_tar1=dropout_tar1,
        dropout_tar2=dropout_tar2,
        gate_type=gate_type,
        bottleneck_depth=bottleneck_depth,
        pooling_strategy=pooling_strategy,
        attn_dropout=attn_dropout,
        ffn_expand_ratio=ffn_expand_ratio
    ).to(train_model["device"])

    criterion = train_model["criterion"]
    device = train_model["device"]
    tar_optimizer = torch.optim.Adam(model.tar.parameters(), lr=tar_lr, weight_decay=1e-4)
    gcn_optimizer = torch.optim.Adam([
        {"params": model.tar.parameters(), "lr": tar_lr},
        {"params": model.gcn.parameters(), "lr": gcn_lr}
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(gcn_optimizer, step_size=10, gamma=gamma)

    # === TAR Stage (increase epochs) ===
    model.gcn.requires_grad_(False)
    model.tar.requires_grad_(True)
    for _ in range(10):  # Increase epochs
        train_tar_stage(model, train_model["train_loader"], tar_optimizer, criterion, device=device, alpha=alpha, beta=beta, temperature=temp)

    # === GCN Stage (increase epochs) ===
    model.tar.requires_grad_(False)
    model.gcn.requires_grad_(True)
    best_val_acc = 0.0
    for _ in range(10):
        train_gcn_stage(model, train_model["train_loader"], gcn_optimizer, criterion, device=device)
        _, _, val_acc, _, _, _ = evaluate(model, train_model["test_loader"], criterion, device=device) 
        scheduler.step()
        best_val_acc = max(best_val_acc, val_acc)

    return best_val_acc


# === Wrapper Function for Optuna ===
def make_objective(train_model):
    return lambda trial: objective(trial, train_model)
