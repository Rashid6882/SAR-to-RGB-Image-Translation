# --------------------------- IMPORTS ---------------------------
import os
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from pytorch_msssim import ssim
from lpips import LPIPS

# --------------------------- DEVICE ---------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# ------------------------ DATASET ------------------------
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
            T.Normalize([0.5, 0.5, 0.5],
                        [0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f = self.files[idx]
        sar = Image.open(os.path.join(self.sar_dir, f)).convert("L")
        rgb = Image.open(os.path.join(self.rgb_dir, f)).convert("RGB")
        return self.t_sar(sar), self.t_rgb(rgb)

# ------------------------ PATHS ------------------------
BASE_DIR = os.getcwd()
VAL_DIR = os.path.join(BASE_DIR, "val", "val")
MODEL_PATH = os.path.join(BASE_DIR, "RESULTS", "BEST_MODEL_epoch_20.pth")

# ------------------------ DATALOADER ------------------------
val_loader = DataLoader(
    SARDataset(VAL_DIR),
    batch_size=1,
    shuffle=False,
    num_workers=0
)

# -------------------- GENERATOR MODEL --------------------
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
            B, C, self.kernel_size*self.kernel_size, H, W
        )
        patches = torch.nn.functional.unfold(
            x, self.kernel_size, padding=1
        ).view(B, C, self.kernel_size*self.kernel_size, H, W)

        return (kernels * patches).sum(dim=2)

class DynamicGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = nn.Conv2d(1, 64, 3, padding=1)
        self.dynamic = DynamicConv(64)
        self.unet = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 7, padding=3),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.initial(x)
        x = self.dynamic(x)
        return self.unet(x)

# -------------------- LOAD MODEL --------------------
G = DynamicGenerator().to(device)
G.load_state_dict(
    torch.load(MODEL_PATH, map_location=device, weights_only=True)
)
G.eval()

print("Model loaded.")

# -------------------- METRICS --------------------
lpips_fn = LPIPS(net="alex").to(device)

psnr_total = 0.0
ssim_total = 0.0
lpips_total = 0.0

def psnr(pred, target):
    mse = torch.mean((pred - target) ** 2)
    return 10 * torch.log10(1 / mse)

# -------------------- EVALUATION LOOP --------------------
with torch.no_grad():
    for sar, real_rgb in tqdm(val_loader, desc="Evaluating"):
        sar = sar.to(device)
        real_rgb = real_rgb.to(device)

        fake_rgb = G(sar)

        # Convert from [-1,1] to [0,1]
        fake_rgb_01 = (fake_rgb + 1) / 2
        real_rgb_01 = (real_rgb + 1) / 2

        psnr_total += psnr(fake_rgb_01, real_rgb_01).item()
        ssim_total += ssim(fake_rgb_01, real_rgb_01, data_range=1).item()
        lpips_total += lpips_fn(fake_rgb, real_rgb).item()

# -------------------- RESULTS --------------------
n = len(val_loader)

print("\nEvaluation Results")
print("Average PSNR :", psnr_total / n)
print("Average SSIM :", ssim_total / n)
print("Average LPIPS :", lpips_total / n)
