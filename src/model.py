# Mała sieć splotowa dla SSVEP, wzorowana na Guney i in. (2021, IEEE TBME).
# Wejście: (próby, 3 pasma, 8 kanałów, próbki). Wyjście: ocena każdego z 12 celów.
import torch
from torch import nn

N_BANDS = 3
N_CHANNELS = 8
N_TARGETS = 12


class SSVEPNet(nn.Module):
    def __init__(self, n_samples, n_filters=64):
        super().__init__()
        self.bands = nn.Conv2d(N_BANDS, 1, 1, bias=False)  # ważona suma pasm
        nn.init.constant_(self.bands.weight, 1 / N_BANDS)
        self.layers = nn.Sequential(
            nn.Conv2d(1, n_filters, (N_CHANNELS, 1)),  # filtry przestrzenne
            nn.Dropout(0.3),
            nn.Conv2d(n_filters, n_filters, (1, 2), stride=(1, 2)),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv2d(n_filters, n_filters, (1, 10), padding="same"),
            nn.Dropout(0.8),
            nn.Flatten(),
            nn.Linear(n_filters * (n_samples // 2), N_TARGETS),
        )

    def forward(self, x):
        return self.layers(self.bands(x))
