import os, torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image

device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("data/images/synthetic", exist_ok=True)

# Hyperparams (keep small for demo)
z_dim = 100
batch_size = 32
epochs = 3
img_size = 64

# Data
transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

dataset = datasets.ImageFolder("data/images/raw", transform=transform)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Models
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.Linear(512, img_size * img_size * 3),
            nn.Tanh()
        )
    def forward(self, z):
        x = self.net(z)
        return x.view(-1, 3, img_size, img_size)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(img_size * img_size * 3, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

G, D = Generator().to(device), Discriminator().to(device)
opt_G = torch.optim.Adam(G.parameters(), lr=0.0002)
opt_D = torch.optim.Adam(D.parameters(), lr=0.0002)
criterion = nn.BCELoss()

# Training
for epoch in range(epochs):
    for real, _ in loader:
        real = real.to(device)
        bs = real.size(0)

        # Train D
        z = torch.randn(bs, z_dim).to(device)
        fake = G(z)
        loss_D = criterion(D(real), torch.ones(bs,1).to(device)) + \
                 criterion(D(fake.detach()), torch.zeros(bs,1).to(device))
        opt_D.zero_grad(); loss_D.backward(); opt_D.step()

        # Train G
        z = torch.randn(bs, z_dim).to(device)
        fake = G(z)
        loss_G = criterion(D(fake), torch.ones(bs,1).to(device))
        opt_G.zero_grad(); loss_G.backward(); opt_G.step()

    print(f"Epoch {epoch+1}/{epochs} | D: {loss_D.item():.4f} | G: {loss_G.item():.4f}")

# Save samples
with torch.no_grad():
    z = torch.randn(16, z_dim).to(device)
    samples = G(z)
    for i, img in enumerate(samples):
        save_image(img, f"data/images/synthetic/gan_{i}.png", normalize=True)

print("GAN image generation complete.")