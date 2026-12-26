import torch
from torch import nn
from torch.nn import functional as F

MODELS = ("LSTM", "GRU", "TCN")


class ResidualBlock(nn.Module):
    def __init__(self, dilation, dropout):
        super().__init__()
        self.pad = 2 * dilation
        self.layers = nn.Sequential(
            nn.Conv1d(48, 48, 3, dilation=dilation, bias=False),
            nn.BatchNorm1d(48), nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.layers(F.pad(x, (self.pad, 0)))


class ActivityModel(nn.Module):
    def __init__(self, name, dropout=0.2, spread=True, motion=False):
        super().__init__()
        self.motion = motion
        self.stem = nn.Sequential(
            nn.ConstantPad1d((5, 0), 0),
            nn.Conv1d(12 if motion else 6, 48, 7, stride=2, bias=False),
            nn.BatchNorm1d(48), nn.GELU(),
        )
        self.tcn = name == "TCN"
        self.spread = spread
        width = {"LSTM": 72, "GRU": 88, "TCN": 48}[name]
        if self.tcn:
            self.encoder = nn.Sequential(
                *(ResidualBlock(d, dropout) for d in (1, 2, 4, 8, 16))
            )
        else:
            cell = nn.LSTM if name == "LSTM" else nn.GRU
            self.encoder = cell(48, width, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(width * (2 if spread else 1), 6)
        )

    def forward(self, x):
        if self.motion:
            movement = torch.asinh(30 * (x - x.mean(1, keepdim=True)))
            x = torch.cat((x, movement), dim=2)
        h = self.stem(x.transpose(1, 2))
        if self.tcn:
            h = self.encoder(h).transpose(1, 2)
        else:
            h, _ = self.encoder(h.transpose(1, 2))
        features = h.mean(1)
        if self.spread:
            features = torch.cat((features, h.std(1, correction=0)), dim=1)
        return self.head(features)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
