import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import pandas as pd
from PIL import Image
from src.model import CRNN, DEEPCRNN, DCRNN, RESNETCRNN, ResNet18_SE_CRNN
from src.engine import evaluate, train_one_epoch
from src.utils import EarlyStopping, get_logger, log_epoch_metrics, save_checkpoint, load_checkpoint

# CONFIG
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_HEIGHT = 32
IMG_WIDTH = 128

BATCH_SIZE = 32
EPOCHS = 60
LR = 1e-5   # lower LR for finetuning

# ---- IIIT5K Paths ----
ROOT_DIR = "data/IIIT5k_words/IIIT5K"
TRAIN_CSV = os.path.join(ROOT_DIR, "iiit5k_train.csv")
VALID_CSV = os.path.join(ROOT_DIR, "iiit5k_valid.csv")
TEST_CSV  = os.path.join(ROOT_DIR, "iiit5k_test.csv")

# ---- Synth90k pretrained weights ----
PRETRAINED_PATH = "runs/run7/model.pth"
RUN_NAME = "finetune_runs/finetune_run5"

# ---- Characters ----
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
char2idx = {c: i+1 for i, c in enumerate(CHARS)}
idx2char = {i+1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1


# DATASET
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, csv_file, transform=None, augment=False):
        self.samples = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.augment = augment

    def encode_label(self, text):
        return [char2idx[c] for c in str(text) if c in char2idx]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples.iloc[idx]
        img_path = os.path.join(self.root_dir, sample["image_name"])
        text = sample["labels"]

        img = Image.open(img_path).convert("L")
        if self.transform:
            img = self.transform(img)

        label = torch.tensor(self.encode_label(text), dtype=torch.long)
        return img, label, str(text)


def ctc_collate(batch):
    imgs, labels, texts = zip(*batch)
    imgs = torch.stack(imgs, 0)
    return imgs, labels, texts

# MAIN FINETUNE
def main():

    logger = get_logger(log_dir=RUN_NAME, name=RUN_NAME+"ocr")

    train_tfms = transforms.Compose([
        # Resize Image
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),

        # Random rotation (-2 to 2 degrees) with 50% prob
        transforms.RandomApply(
            [transforms.RandomRotation(degrees=2, fill=0)],
            p=0.5
        ),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    val_tfms = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = CustomDataset(ROOT_DIR, TRAIN_CSV, transform=train_tfms)
    val_dataset   = CustomDataset(ROOT_DIR, VALID_CSV, transform=val_tfms)
    test_dataset   = CustomDataset(ROOT_DIR, TEST_CSV, transform=val_tfms)

    train_loader = DataLoader(train_dataset, BATCH_SIZE, True, collate_fn=ctc_collate)
    val_loader   = DataLoader(val_dataset, BATCH_SIZE, False, collate_fn=ctc_collate)
    test_loader   = DataLoader(test_dataset, BATCH_SIZE, False, collate_fn=ctc_collate)

    model = RESNETCRNN(NUM_CLASSES).to(DEVICE)

    # ---------------- LOAD PRETRAINED ----------------
    logger.info("Loading Synth90k pretrained weights...")
    checkpoint = torch.load(PRETRAINED_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    early_stopper = EarlyStopping(patience=10)

    optimizer = optim.RMSprop(model.parameters(), lr=1e-4, weight_decay=1e-5)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_cer = float("inf")
    best_model_pth = os.path.join(RUN_NAME, "finetuned_model.pth")

    for epoch in range(EPOCHS):
        # # Unfreezing layer after specific epoch for gradually increasing accuracy.
        # if epoch == 5:
        #     logger.info("Unfreezing CNN layers...")
        #     for param in model.cnn.parameters():
        #         param.requires_grad = True

        loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)

        valid_acc, val_metrics = evaluate(model, val_loader)
        val_cer = val_metrics["CER"]

        scheduler.step(val_cer)
        early_stopper(logger, val_metrics["CER"])

        log_epoch_metrics(
            logger,
            epoch + 1,
            train_acc,
            loss,
            valid_acc,
            val_metrics
        )

        if val_cer < best_cer:
            best_cer = val_cer
            save_checkpoint({
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "train_accuracy": train_acc,
                "valid_accuracy": valid_acc,
                "best_cer": best_cer
            }, best_model_pth)
            print("Best model saved!")
    
    logger.info("Evaluating on Test Set...")
    if os.path.exists(best_model_pth):
        _, _ = load_checkpoint(best_model_pth, model, optimizer)
    else:
        logger.warning(f"No checkpoint found at {best_model_pth}. Evaluating current in-memory model.")

    test_acc, test_metrics = evaluate(model, test_loader)
    logger.info(f"Test Accuracy: {test_acc:.4f}")
    for key, value in test_metrics.items():
        logger.info(f"{key}: {value:.4f}")

    logger.info("Finetuning Complete.")


if __name__ == "__main__":
    main()
