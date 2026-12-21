from torch import nn
IMAGE_SIZE = 48
NUM_CLASSES = 7

class FERCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.0, batchnorm=False):
        super().__init__()

        def block(c_in, c_out):
            layers = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)]
            if batchnorm:
                layers.append(nn.BatchNorm2d(c_out))     # strategy B
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            return layers

        # 48 -> 24 -> 12 -> 6 after three conv blocks
        self.features = nn.Sequential(*block(1, 32), *block(32, 64), *block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),                          # strategy A (does nothing when dropout = 0)
            nn.Linear(128 * (IMAGE_SIZE // 8) ** 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))