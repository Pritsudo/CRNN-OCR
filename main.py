import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from config.config import *
from src.dataset import CustomDataset, ctc_collate
from src.model import CRNN, DCRNN, DEEPCRNN, ResNet18_SE_CRNN
from src.engine import train_one_epoch, evaluate
from src.utils import EarlyStopping, save_checkpoint, load_checkpoint, store_model_skeleton, get_logger, log_epoch_metrics

def main():
    logger = get_logger(log_dir=RUN_NAME, name=RUN_NAME+"ocr")

    train_tfms = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.RandomRotation(2),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    val_tfms = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = CustomDataset(ROOT_DIR, TRAIN_CSV, train_tfms)
    val_dataset   = CustomDataset(ROOT_DIR, VALID_CSV, val_tfms)
    test_dataset  = CustomDataset(ROOT_DIR, TEST_CSV, val_tfms)

    train_loader = DataLoader(train_dataset, BATCH_SIZE, True, collate_fn=ctc_collate)
    val_loader   = DataLoader(val_dataset, BATCH_SIZE, False, collate_fn=ctc_collate)
    test_loader  = DataLoader(test_dataset, BATCH_SIZE, False, collate_fn=ctc_collate)

    model = ResNet18_SE_CRNN(NUM_CLASSES).to(DEVICE)
    
    # model = DEEPCRNN(
    #     img_channel=1,
    #     img_height=IMG_HEIGHT,
    #     img_width=IMG_WIDTH,
    #     num_class=NUM_CLASSES
    # ).to(DEVICE)

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    
    optimizer = optim.Adam(model.parameters(), lr=LR)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=6
    )

    early_stopper = EarlyStopping(patience=10)

    start_epoch = 0
    best_cer = float("inf")

    # Training Resume Logic
    if RESUME_TRAINING and os.path.exists(MODEL_WEIGHTS):
        start_epoch, best_cer = load_checkpoint(MODEL_WEIGHTS, model, optimizer)
   
    # Storing model architecture
    store_model_skeleton(folder=RUN_NAME, model=model)

    new_weights_pth = os.path.join(RUN_NAME, "model.pth")
    
    for epoch in range(start_epoch, EPOCHS):

        loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        valid_acc, val_metrics = evaluate(model, val_loader)
        val_cer = val_metrics["CER"]

        log_epoch_metrics(
        logger,
        epoch + 1,
        train_acc,
        loss,
        valid_acc,
        val_metrics
        )

        scheduler.step(val_metrics["CER"])
        early_stopper(logger, val_metrics["CER"])

        if early_stopper.early_stop:
            logger.info("Early stopping triggered.")
            break
        
        if val_cer < best_cer:
            best_cer = val_cer
            save_checkpoint({
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "train_accuracy": train_acc,
                "valid_accuracy": valid_acc,
                "best_cer": best_cer
            }, new_weights_pth)

    logger.info("Evaluating on Test Set...")
    if os.path.exists(new_weights_pth):
        _, _ = load_checkpoint(new_weights_pth, model, optimizer)
    else:
        logger.warning(f"No checkpoint found at {new_weights_pth}. Evaluating current in-memory model.")

    test_acc, test_metrics = evaluate(model, test_loader)
    logger.info(f"Test Accuracy: {test_acc:.4f}")
    for key, value in test_metrics.items():
        logger.info(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
