"""All the settings in one place. Change values here, not inside the other files."""

from pathlib import Path

ROOT = Path(__file__).parent

# Where the two Kaggle datasets are. Online version: inside this folder, so they are part of the repo.
# Keep the names lowercase: the server runs Linux, where "Test" and "test" are different folders.
TRAIN_DIR = ROOT / "data" / "train"   # the "new_new_new_lwc_u" dataset (Cancer + Val_Cancer)
TEST_DIR = ROOT / "data" / "test"     # the "Testing_new_new" dataset (P101, P102, ...)

CHECKPOINT_DIR = ROOT               # best_unet.pth and mask_info.json are in this folder
OUTPUT_DIR = ROOT / "outputs"

# The 200-epoch Kaggle model (best epoch: 181)
KAGGLE_MODEL = ROOT / "best_unet.pth"
MODEL_FILE = KAGGLE_MODEL

# Training
IMG_SIZE = 256        # images are resized to IMG_SIZE x IMG_SIZE (256 fits well in 6 GB VRAM)
BATCH_SIZE = 8
EPOCHS = 10
LR = 1e-3
NUM_WORKERS = 4       # set to 0 if you get DataLoader errors on Windows
BASE_CHANNELS = 32    # U-Net width; 32 is light, 64 is the original paper's size
SEED = 42

# Tumor level = tumor area / liver area (or / image area if masks have no liver label).
# These cut-offs are a starting point only: agree on real ones with your professor.
LEVEL_THRESHOLDS = [
    (0.0, "No tumor"),
    (0.05, "Low"),
    (0.20, "Medium"),
    (1.01, "High"),
]
