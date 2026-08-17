import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :].to(x.device)


class TARBlock(nn.Module):
    def __init__(self, in_channels=129, hidden_dim=96,nhead=2,dim_feedforward=384,dropout_tar1=0.3, dropout_tar2=0.4,num_layers=2,conv_channels=42):
        super(TARBlock, self).__init__()
        self.conv1a = nn.Conv2d(in_channels, conv_channels, kernel_size=2, stride=1, padding=0)
        self.conv1b = nn.Conv2d(in_channels, conv_channels, kernel_size=2, stride=1, padding=0)
        self.bn1a = nn.BatchNorm2d(conv_channels)
        self.bn1b = nn.BatchNorm2d(conv_channels)
        self.dropout1 = nn.Dropout(dropout_tar1)

        self.conv2 = nn.Conv2d(2*conv_channels, hidden_dim, kernel_size=2, stride=2, padding=0)
        self.dropout2 = nn.Dropout(dropout_tar2)
        self.norm_transformer_input = nn.LayerNorm(hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            batch_first=True,
            dim_feedforward=dim_feedforward,
            dropout=0.3,
            activation="relu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_encoder = PositionalEncoding(d_model=hidden_dim)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        out1 = self.dropout1(self.bn1a(F.relu(self.conv1a(x))))
        out2 = self.dropout1(self.bn1b(F.relu(self.conv1b(x))))
        out = torch.cat([out1, out2], dim=1)
        out = self.dropout2(F.relu(self.conv2(out)))

        B, C, H, W = out.shape
        out = out.view(B, C, H * W).permute(0, 2, 1)
        out = self.norm_transformer_input(out)
        transformer_input = self.pos_encoder(out)
        out = self.transformer(transformer_input) + transformer_input
        return out


def compute_adjacency(embeddings):
    normed = F.normalize(embeddings, p=2, dim=-1, eps=1e-5)
    adj = torch.bmm(normed, normed.transpose(1, 2))
    adj = torch.clamp(adj, min=-0.999, max=0.999)
    return 0.9 * adj + 0.1 * torch.eye(adj.size(1), device=adj.device).unsqueeze(0)


class GraphConvolutionCheb(nn.Module):
    def __init__(self, in_features, hidden_dim, out_features, K, dropout=0.4):
        super(GraphConvolutionCheb, self).__init__()
        self.K = K
        self.dropout = nn.Dropout(dropout)
        self.weights_1 = nn.ParameterList([
            nn.Parameter(torch.empty(in_features, hidden_dim)) for _ in range(K + 1)
        ])
        for w in self.weights_1:
            nn.init.xavier_uniform_(w)

        self.weights_2 = nn.ParameterList([
            nn.Parameter(torch.empty(hidden_dim, out_features)) for _ in range(K + 1)
        ])
        for w in self.weights_2:
            nn.init.xavier_uniform_(w)

    def forward(self, x, laplacian_list):
        out = 0
        for k in range(self.K + 1):
            T_k = laplacian_list[k]
            support = torch.bmm(T_k, x)
            out += support @ self.weights_1[k]
        out = F.relu(out)
        out = self.dropout(out)

        final = 0
        for k in range(self.K + 1):
            T_k = laplacian_list[k]
            support = torch.bmm(T_k, out)
            final += support @ self.weights_2[k]
        return final


class TTARDGCN(nn.Module):
    def __init__(self, in_channels=129, hidden_dim=96, gcn_out=4, cheb_k=3,nhead=4, dim_feedforward=384, dropout_tar1=0.3, dropout_tar2=0.4, dropout_gcn=0.4,num_layers=2,conv_channels=42):
        super(TTARDGCN, self).__init__()
        self.tar = TARBlock(in_channels, hidden_dim,nhead,dim_feedforward,dropout_tar1,dropout_tar2,num_layers=num_layers,conv_channels=conv_channels)
        self.gcn = GraphConvolutionCheb(hidden_dim, hidden_dim, gcn_out, cheb_k,dropout_gcn)
        self.tar_classifier = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(4)])
        self.gcn_classifier = nn.ModuleList([nn.Linear(gcn_out, 1) for _ in range(4)])
        self.cheb_k = cheb_k

    def forward(self, x):
        features = self.tar(x)
        features = F.dropout(features, p=0.3, training=self.training)
        A = compute_adjacency(features)

        B, N, _ = A.shape
        I = torch.eye(N, device=x.device).unsqueeze(0)
        A_hat = A
        D = torch.clamp(A_hat.sum(dim=-1), min=1e-5)
        D_inv_sqrt = D.pow(-0.5)
        D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0.0
        D_hat = torch.diag_embed(D_inv_sqrt)
        L = I - torch.bmm(torch.bmm(D_hat, A_hat), D_hat)

        laplacians = [I.repeat(B, 1, 1), L]
        for k in range(2, self.cheb_k + 1):
            T_k = 2 * torch.bmm(L, laplacians[-1]) - laplacians[-2]
            laplacians.append(torch.clamp(T_k, -1e3, 1e3))

        out = self.gcn(features, laplacians)
        logits = [cls(out.mean(dim=1)).squeeze(1) for cls in self.gcn_classifier]
        return torch.stack(logits, dim=1)


def contextual_loss(embeddings, temperature=0.5, eps=1e-5):
    B, N, D = embeddings.size()
    normed = F.normalize(embeddings, p=2, dim=-1)
    sim_matrix = torch.bmm(normed, normed.transpose(1, 2))
    sim_matrix = torch.clamp(sim_matrix, min=-1 + eps, max=1 - eps)
    dists = 1.0 - sim_matrix
    min_dists = torch.clamp(dists.min(dim=2, keepdim=True).values, min=eps)
    norm_dists = dists / min_dists
    weights = torch.exp(torch.clamp((1.0 - norm_dists) / temperature, max=10))
    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    prob_matrix = weights / (weights.sum(dim=2, keepdim=True) + eps)
    max_probs, _ = prob_matrix.max(dim=1)
    return -torch.log(torch.clamp(max_probs.mean(dim=1), min=1e-6)).mean()
