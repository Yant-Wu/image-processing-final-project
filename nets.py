"""時序模型的網路結構（baseline_dl.py 訓練、detector.py 推論共用同一份定義）。

輸入都是 make_windows.py 的 X_seq：(N, T, F)，T = 窗口長度 × 20 Hz，F = 12 個特徵（已標準化、缺值填 0）。
輸出是一個 logit（還沒經過 sigmoid），sigmoid 之後就是前兆機率。

    cnn   1D-CNN：3 層時間方向的卷積，再把整段時間平均和取最大值。看的是「局部的動作形狀」
    lstm  LSTM：依時間順序讀完整個窗口，用最後的隱藏狀態判斷
    vit   時間序列版的 ViT：把窗口每 patch 個取樣點切成一段（像 ViT 把影像切成小方塊），
          每段變成一個 token，加上位置編碼和分類用的 [CLS] token，經過 Transformer encoder

用法：
    from nets import build_net
    net = build_net("vit", n_feat=12, n_steps=20)
"""
from __future__ import annotations

import torch
from torch import nn


class CNN1D(nn.Module):
    def __init__(self, n_feat: int = 12, n_steps: int = 20, ch: int = 32, dropout: float = 0.2):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 3, padding=1), nn.BatchNorm1d(o), nn.ReLU())

        self.body = nn.Sequential(block(n_feat, ch), block(ch, 2 * ch), block(2 * ch, 2 * ch))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * ch, 1))

    def forward(self, x):                      # x: (N, T, F)
        h = self.body(x.transpose(1, 2))       # (N, C, T)
        h = torch.cat([h.mean(2), h.amax(2)], 1)
        return self.head(h).squeeze(1)


class LSTMNet(nn.Module):
    def __init__(self, n_feat: int = 12, n_steps: int = 20, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(1)


class TimeViT(nn.Module):
    def __init__(self, n_feat: int = 12, n_steps: int = 20, patch: int = 2, dim: int = 32, depth: int = 2,
                 heads: int = 4, mlp: int = 64, dropout: float = 0.1):
        super().__init__()
        assert n_steps % patch == 0, "窗口取樣點數要能被 patch 整除"
        self.patch = patch
        n_tok = n_steps // patch
        self.embed = nn.Linear(patch * n_feat, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n_tok + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, mlp, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, x):                      # x: (N, T, F)
        n, t, f = x.shape
        tok = self.embed(x.reshape(n, t // self.patch, self.patch * f))
        tok = torch.cat([self.cls.expand(n, -1, -1), tok], 1) + self.pos
        return self.head(self.encoder(tok)[:, 0]).squeeze(1)


NETS = {"cnn": CNN1D, "lstm": LSTMNet, "vit": TimeViT}


def build_net(name: str, **kwargs) -> nn.Module:
    return NETS[name](**kwargs)
