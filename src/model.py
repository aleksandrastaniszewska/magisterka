# Dwie sieci splotowe dla SSVEP:
#   SSVEPNet - wzorowana na Guney i in. (2021, IEEE TBME), korzysta z 3 pasm,
#   EEGNet   - wg Lawhern i in. (2018, J. Neural Eng.), korzysta tylko z pasma 6-50 Hz;
#              bez ograniczenia normy wag z oryginału.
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


class EEGNet(nn.Module):
    def __init__(self, n_samples, f1=8, depth=2, f2=16, kernel=125):
        super().__init__()
        self.layers = nn.Sequential(
            # filtry w czasie (kernel = pół sekundy przy 250 Hz)
            nn.ZeroPad2d(((kernel - 1) // 2, kernel // 2, 0, 0)),
            nn.Conv2d(1, f1, (1, kernel), bias=False),
            nn.BatchNorm2d(f1),
            # filtry przestrzenne: osobne dla każdego filtra w czasie
            nn.Conv2d(f1, f1 * depth, (N_CHANNELS, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * depth),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.5),
            # splot rozdzielny (w czasie, potem mieszanie filtrów)
            nn.ZeroPad2d((7, 8, 0, 0)),
            nn.Conv2d(f1 * depth, f1 * depth, (1, 16), groups=f1 * depth, bias=False),
            nn.Conv2d(f1 * depth, f2, 1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.5),
            nn.Flatten(),
            nn.Linear(f2 * (n_samples // 4 // 8), N_TARGETS),
        )

    def forward(self, x):
        return self.layers(x[:, :1])  # tylko pierwsze pasmo (6-50 Hz)


# nazwa: (klasa, nazwa w wynikach, przedrostek pliku w models/)
MODELS = {"ssvepnet": (SSVEPNet, "DNN", "dnn"), "eegnet": (EEGNet, "EEGNet", "eegnet")}
