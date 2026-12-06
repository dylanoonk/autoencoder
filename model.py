import torch.nn as nn

class Autoencoder(nn.Module):
    def __init__(self, latent_dim=1024):
        super().__init__()
        # N, 3, 96, 96
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),  # N, 32, 48, 48
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # N, 64, 24, 24
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),  # N, 128, 12, 12
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),  # N, 256, 6, 6
            nn.ReLU(),
            nn.Flatten(),  # N, 9216
            nn.Linear(256 * 6 * 6, latent_dim),  # N, latent_dim
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256 * 6 * 6),
            nn.ReLU(),
            nn.Unflatten(1, (256, 6, 6)),  # N, 256, 6, 6
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # N, 128, 12, 12
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # N, 64, 24, 24
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # N, 32, 48, 48
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),  # N, 3, 96, 96
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))