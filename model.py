import torch
import torch.nn as nn

class VisionEncoder(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), # 64x64
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # 32x32
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # 16x16
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), # 8x8
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, embed_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.conv(x)

class TextEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, embed_dim, batch_first=True)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hn, _) = self.lstm(embedded)
        return hn[-1] # Take last hidden state

class PathDecoder(nn.Module):
    def __init__(self, embed_dim, num_points=10):
        super().__init__()
        self.num_points = num_points
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_points * 2),
            nn.Sigmoid() # Output normalized coordinates [0, 1]
        )

class MultiModalModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=256):
        super().__init__()
        self.vision_encoder = VisionEncoder(embed_dim)
        self.text_encoder = TextEncoder(vocab_size, embed_dim)
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim * 2, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10 * 2),
            nn.Sigmoid()
        )

    def forward(self, image, text):
        img_features = self.vision_encoder(image)
        text_features = self.text_encoder(text)
        combined = torch.cat([img_features, text_features], dim=1)
        path = self.decoder(combined)
        return path.view(-1, 10, 2)
