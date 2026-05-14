import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt

# ---------------- DEVICE ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

# ---------------- MODEL ----------------
class DynamicConv(nn.Module):
    def __init__(self, in_channels, kernel_size=3):
        super().__init__()
        self.k = kernel_size
        self.kernel_gen = nn.Conv2d(
            in_channels,
            in_channels * kernel_size * kernel_size,
            kernel_size=3,
            padding=1
        )

    def forward(self, x):
        B, C, H, W = x.shape
        kernels = self.kernel_gen(x).view(B, C, self.k*self.k, H, W)
        patches = F.unfold(x, self.k, padding=1).view(B, C, self.k*self.k, H, W)
        return (kernels * patches).sum(dim=2)

class DynamicGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = nn.Conv2d(1, 64, 3, padding=1)
        self.dynamic = DynamicConv(64)

        # IMPORTANT: same name as training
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

# ---------------- PATHS ----------------
BASE_DIR = os.getcwd()
MODEL_PATH = os.path.join(BASE_DIR, "model", "BEST_MODEL_epoch9.pth")
TEST_SAR_DIR = os.path.join(BASE_DIR, "input")
SAVE_DIR = os.path.join(BASE_DIR, "TEST_RESULTS")
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- LOAD MODEL ----------------
model = DynamicGenerator().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("Model loaded")

# ---------------- TRANSFORM ----------------
transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.5], [0.5])
])

# ---------------- INFERENCE ----------------
with torch.no_grad():
    for img_name in os.listdir(TEST_SAR_DIR):

        if not img_name.lower().endswith((".png", ".jpg", ".jpeg", ".tif")):
            continue

        sar_path = os.path.join(TEST_SAR_DIR, img_name)
        sar_img = Image.open(sar_path).convert("L")
        sar_tensor = transform(sar_img).unsqueeze(0).to(DEVICE)

        fake_rgb = model(sar_tensor)
        fake_rgb = (fake_rgb + 1) / 2
        fake_rgb = fake_rgb.squeeze(0).cpu().permute(1, 2, 0).numpy()

        # Display
        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(sar_img, cmap="gray")
        plt.title("SAR Image")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(fake_rgb)
        plt.title("Generated RGB")
        plt.axis("off")

        plt.tight_layout()
        plt.show()

        # Save
        plt.imsave(os.path.join(SAVE_DIR, img_name), fake_rgb)

print("Inference completed. Results saved in:", SAVE_DIR)
