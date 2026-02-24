import os
import torch

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image
IMG_HEIGHT = 32
IMG_WIDTH = 128

# Training
BATCH_SIZE = 32
EPOCHS = 60
LR = 0.001

# Dataset
ROOT_DIR = "data/synth90k"
TRAIN_CSV = os.path.join(ROOT_DIR, "synth90k_train.csv")
VALID_CSV = os.path.join(ROOT_DIR, "synth90k_valid.csv")
TEST_CSV  = os.path.join(ROOT_DIR, "synth90k_test.csv")

# Model
RUN_NAME = "runs/run1"
# Model Training Resume
RESUME_TRAINING = False
MODEL_WEIGHTS = "runs/run2/model.pth"

# Characters
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
char2idx = {c: i+1 for i, c in enumerate(CHARS)}
idx2char = {i+1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1  # +1 for CTC blank
