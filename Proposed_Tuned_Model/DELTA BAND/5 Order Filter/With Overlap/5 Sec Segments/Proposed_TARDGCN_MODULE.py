import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads,attn_dropout=0.0, ffn_expand_ratio=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads,dropout=attn_dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * ffn_expand_ratio),
            nn.ReLU(),
            nn.Linear(embed_dim * ffn_expand_ratio, embed_dim)
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm_ffn(x + ffn_out)
        return x

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, pool_type='max'):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 1), padding=(1, 0))
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

        if pool_type == 'max':
            self.pool = nn.MaxPool2d(kernel_size=2)
        elif pool_type == 'avg':
            self.pool = nn.AvgPool2d(kernel_size=2)
        else:
            self.pool = nn.Identity()

    def forward(self, x):
        x = self.relu(self.bn(self.conv(x)))
        if x.shape[-1] > 1 and x.shape[-2] > 1:
            return self.pool(x)
        return x


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x, skip):
        x = self.up(x)

        # ✅ Auto-align the skip connection
        if x.shape[2:] != skip.shape[2:]:
            skip = F.interpolate(skip, size=x.shape[2:], mode='bilinear', align_corners=False)

        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class TARBlock(nn.Module):
    def __init__(self, in_channels=129, hidden_dim=96, nhead=4, dropout_tar1=0.3, dropout_tar2=0.4,gate_type="sigmoid",bottleneck_depth=1,pooling_strategy="max",attn_dropout=0.0,ffn_expand_ratio=4):
        super().__init__()
        # Spatial & Temporal dual-path conv
        self.conv1a = nn.Conv2d(in_channels, 42, kernel_size=2)
        self.conv1b = nn.Conv2d(in_channels, 42, kernel_size=2)
        self.bn1a = nn.BatchNorm2d(42)
        self.bn1b = nn.BatchNorm2d(42)
        self.dropout1 = nn.Dropout(dropout_tar1)

        self.conv2 = nn.Conv2d(84, hidden_dim, kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(dropout_tar2)

        # DMSA Attention
        self.spatial_attn = MultiHeadSelfAttention(hidden_dim, nhead,attn_dropout=attn_dropout,ffn_expand_ratio=ffn_expand_ratio)
        self.temporal_attn = MultiHeadSelfAttention(hidden_dim, nhead,attn_dropout=attn_dropout,ffn_expand_ratio=ffn_expand_ratio)
        if gate_type == "sigmoid":
            activation = nn.Sigmoid()
        elif gate_type == "tanh":
            activation = nn.Tanh()
        elif gate_type == "swish":
            activation = nn.SiLU()  # PyTorch version of Swish
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            activation
        )

        # AFB: U-Net Encoder/Decoder
        self.enc1 = ConvBlock(hidden_dim, hidden_dim,pool_type=pooling_strategy)
        self.enc2 = ConvBlock(hidden_dim, hidden_dim,pool_type=pooling_strategy)
        self.bottleneck = nn.Sequential(*[
            ConvBlock(hidden_dim, hidden_dim, pool_type=pooling_strategy)
            for _ in range(bottleneck_depth)
        ])

        self.dec = DecoderBlock(hidden_dim, hidden_dim)
        self.final_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)  # (B, 129, 9, 9)
        out1 = self.dropout1(self.bn1a(F.relu(self.conv1a(x))))
        out2 = self.dropout1(self.bn1b(F.relu(self.conv1b(x))))
        out = torch.cat([out1, out2], dim=1)
        out = self.dropout2(F.relu(self.conv2(out)))  # (B, 96, 4, 4)

        B, C, H, W = out.shape
        out_seq = out.view(B, C, -1).permute(0, 2, 1)  # (B, 16, 96)

        # DMSA
        sa = self.spatial_attn(out_seq)
        ta = self.temporal_attn(out_seq)
        fused = torch.cat([sa, ta], dim=-1)
        G = self.gate(fused)
        fusion = G * sa + (1 - G) * ta  # (B, 16, 96)

        # AFB (U-Net)
        feat = fusion.permute(0, 2, 1).view(B, C, H, W)
        e1 = self.enc1(feat)
        e2 = self.enc2(e1)
        bottleneck = self.bottleneck(e2)
        d = self.dec(bottleneck, e1)
        out = self.final_conv(d)  # (B, 96, 4, 4)
        B, C, H, W = out.shape
        return out.reshape(B, H * W, C)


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
    def __init__(self, in_channels=129, hidden_dim=96, gcn_out=4, cheb_k=3, dropout_gcn=0.4,nhead=2,dropout_tar1=0.3,dropout_tar2=0.4,gate_type="sigmoid",bottleneck_depth=2,pooling_strategy="max",attn_dropout=0.1,ffn_expand_ratio=4):
        super(TTARDGCN, self).__init__()
        self.tar = TARBlock(in_channels,hidden_dim=hidden_dim,nhead=nhead,dropout_tar1=dropout_tar1,dropout_tar2=dropout_tar2,gate_type=gate_type,bottleneck_depth=bottleneck_depth,pooling_strategy=pooling_strategy,attn_dropout=attn_dropout,ffn_expand_ratio=ffn_expand_ratio)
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