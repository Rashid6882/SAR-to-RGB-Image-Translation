# --------------------------- IMPORTS ---------------------------
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm

# --------------------------- DEVICE ---------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(" Device:", device)

# ------------------------ DATASET CLASS ------------------------
class SARDataset(Dataset):
    def __init__(self, root):
        self.sar_dir = os.path.join(root, "SAR")
        self.rgb_dir = os.path.join(root, "RGB")

        self.files = sorted(os.listdir(self.sar_dir))

        self.t_sar = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor(),
            T.Normalize([0.5], [0.5])
        ])

        self.t_rgb = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]

        sar_path = os.path.join(self.sar_dir, file)
        rgb_path = os.path.join(self.rgb_dir, file)

        sar = Image.open(sar_path).convert("L")
        rgb = Image.open(rgb_path).convert("RGB")

        return self.t_sar(sar), self.t_rgb(rgb)

# ------------------------ PATHS------------------------
BASE_DIR = os.getcwd()   

TRAIN_DIR = os.path.join(BASE_DIR, "train", "train")
VAL_DIR   = os.path.join(BASE_DIR, "val", "val")

SAVE_DIR  = os.path.join(BASE_DIR, "RESULTS")
os.makedirs(SAVE_DIR, exist_ok=True)

# ------------------------ DATALOADERS -------------------------
train_loader = DataLoader(
    SARDataset(TRAIN_DIR),
    batch_size=1,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    SARDataset(VAL_DIR),
    batch_size=1,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print(" Training Samples:", len(train_loader.dataset))
print(" Validation Samples:", len(val_loader.dataset))

# -------------------- DYNAMIC FILTER GENERATOR ----------------
class DynamicConv(nn.Module):
    def __init__(self, in_channels, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.kernel_gen = nn.Conv2d(
            in_channels,
            in_channels * kernel_size * kernel_size,
            kernel_size=3,
            padding=1
        )

    def forward(self, x):
        B, C, H, W = x.shape
        kernels = self.kernel_gen(x).view(
            B, C, self.kernel_size * self.kernel_size, H, W
        )
        patches = F.unfold(
            x, self.kernel_size, padding=1
        ).view(B, C, self.kernel_size * self.kernel_size, H, W)

        return (kernels * patches).sum(dim=2)

class DynamicGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.dynamic = DynamicConv(64)

        self.unet = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 3, 7, padding=3),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.initial(x)
        x = self.dynamic(x)
        return self.unet(x)

# ------------------------ DISCRIMINATOR ------------------------
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(4, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 1, 4, 1, 1)
        )

    def forward(self, sar, rgb):
        return self.model(torch.cat([sar, rgb], dim=1))

# ------------------ INIT MODELS, LOSS, OPTIM ------------------
G = DynamicGenerator().to(device)
D = Discriminator().to(device)

criterion_GAN = nn.BCEWithLogitsLoss()
criterion_L1  = nn.L1Loss()

opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

# ------------------------ TRAINING LOOP -----------------------
epochs = 20
best_loss = float("inf")

print("\n Training Started...\n")

for epoch in range(epochs):
    G.train()
    D.train()

    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
    running_G_loss = 0.0

    for sar, rgb in loop:
        sar = sar.to(device)
        rgb = rgb.to(device)

        # ---- Train Discriminator ----
        fake = G(sar)

        real_label = torch.ones_like(D(sar, rgb))
        fake_label = torch.zeros_like(D(sar, fake.detach()))

        loss_D = (
            criterion_GAN(D(sar, rgb), real_label) +
            criterion_GAN(D(sar, fake.detach()), fake_label)
        ) * 0.5

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ---- Train Generator ----
        fake = G(sar)

        loss_G = (
            criterion_GAN(D(sar, fake), real_label) +
            criterion_L1(fake, rgb) * 100
        )

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        running_G_loss += loss_G.item()
        loop.set_postfix(
            LossD=f"{loss_D.item():.4f}",
            LossG=f"{loss_G.item():.4f}"
        )

    avg_loss = running_G_loss / len(train_loader)

    # ---- SAVE BEST MODEL ----
    if avg_loss < best_loss:
        best_loss = avg_loss
        save_path = os.path.join(
            SAVE_DIR, f"BEST_MODEL_epoch_{epoch+1}.pth"
        )
        torch.save(G.state_dict(), save_path)
        print(f" Best Model Updated → {save_path}")

print("\n Training Finished!")
print(f"Best Generator Loss: {best_loss:.4f}")
print(f"Models saved in: {SAVE_DIR}")
