from torch import nn


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__() # 初始化父类
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), # [B, 16, 32, 32]
            nn.ReLU(), # 把负值归零
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # [B, 32, 16, 16]
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(32 * 8 * 8, 10)

    def forward(self, images):
        features = self.features(images)
        features = features.flatten(1)
        return self.classifier(features)