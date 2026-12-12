
import torch
import torch.nn as nn

class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),       # 0
            nn.BatchNorm2d(64),                    # 1
            nn.ReLU(inplace=True),                 # 2
            nn.MaxPool2d(2, 2),                    # 3
            nn.Conv2d(64, 128, 3, padding=1),      # 4
            nn.BatchNorm2d(128),                   # 5
            nn.ReLU(inplace=True),                 # 6
            nn.MaxPool2d(2, 2),                    # 7
            nn.Conv2d(128, 256, 3, padding=1),     # 8
            nn.BatchNorm2d(256),                   # 9
            nn.ReLU(inplace=True),                 # 10
            nn.Conv2d(256, 256, 3, padding=1),     # 11
            nn.BatchNorm2d(256),                   # 12
            nn.ReLU(inplace=True),                 # 13
            nn.MaxPool2d((2, 1), (2, 1)),          # 14
            nn.Conv2d(256, 256, 3, padding=1),     # 15
            nn.BatchNorm2d(256),                   # 16
            nn.ReLU(inplace=True),                 # 17
            nn.MaxPool2d((2, 1), (2, 1)),          # 18
            nn.Conv2d(256, 256, kernel_size=(4, 1)) # 19
        )
    def forward(self, x):
        x = self.cnn(x)
        x = x.squeeze(2)
        x = x.permute(0, 2, 1)
        return x

class SequenceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True
        )
    def forward(self, x):
        x, _ = self.lstm(x)
        return x

class CRNN(nn.Module):
    def __init__(self, num_classes=46):
        super().__init__()
        self.cnn = CNNFeatureExtractor()
        self.sequence_model = SequenceModel()
        self.classifier = nn.Linear(256, num_classes)
    def forward(self, x):
        x = self.cnn(x)
        x = self.sequence_model(x)
        x = self.classifier(x)
        return x.permute(1, 0, 2)
