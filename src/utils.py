
import os
import logging
import torch
import numpy as np
from datetime import datetime
import editdistance
from collections import Counter
from config.config import idx2char, DEVICE


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, logger, metric):
        if self.best_score is None:
            self.best_score = metric
            return

        if metric > self.best_score - self.min_delta:
            self.counter += 1
            logger.info(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = metric
            self.counter = 0


def get_logger(log_dir="logs", name="ocr_logger"):
    """
    Creates a logger that logs to both console and file.
    """

    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"training_{timestamp}.log")

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # Avoid duplicate logs

    # Formatter
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info("Logger initialized.")
    logger.info(f"Logging to file: {log_file}")

    return logger


def log_epoch_metrics(logger, epoch, train_acc, loss, acc, metrics):
    """
    Logs training/validation metrics in structured way.
    """

    logger.info(f"Epoch {epoch}")
    logger.info(f"Train Loss: {loss:.4f}")
    logger.info(f"Train Accuracy: {train_acc:.4f}")
    logger.info(f"Valid Accuracy: {acc:.4f}")

    for key, value in metrics.items():
        logger.info(f"{key}: {value:.4f}")

    logger.info("-" * 50)


def store_model_skeleton(folder, model):
    file_pth = os.path.join(folder, "model.txt")

    if not os.path.exists(file_pth):
        with open(file_pth, "w") as f:
            f.write(str(model))


def save_checkpoint(state, filename):
    torch.save(state, filename)


def load_checkpoint(filename, model, optimizer):
    checkpoint = torch.load(filename, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint["epoch"], checkpoint.get("best_cer", float("inf"))

def decode(preds):
    preds = preds.argmax(2)
    texts = []

    for pred in preds:
        string_out = ""
        prev = 0
        for p in pred:
            p = p.item()
            if p != prev and p != 0:
                string_out += idx2char.get(p, "")
            prev = p
        texts.append(string_out)

    return texts

def compute_metrics(preds, gts):
    total_chars, total_char_errors = 0, 0
    total_words, total_word_errors = 0, 0
    true_positive = false_positive = false_negative = 0
    # For calculating sequence accuracy
    correct_positions, total_positions = 0, 0
    edit_distances = []

    for pred, gt in zip(preds, gts):
        # Edit Distance
        ed = editdistance.eval(pred, gt)
        edit_distances.append(ed)

        # Squeuence Accuracy
        min_len = min(len(pred), len(gt))
        for i in range(min_len):
            if pred[i] == gt[i]:
                correct_positions += 1

        total_positions += len(gt)

        # CER
        total_chars += len(gt)
        total_char_errors += ed

        gt_words = gt.split()
        pred_words = pred.split()

        total_words += len(gt_words)
        total_word_errors += editdistance.eval(pred_words, gt_words)

        pred_counter = Counter(pred)
        gt_counter = Counter(gt)

        for char in pred_counter:
            true_positive += min(pred_counter[char], gt_counter.get(char, 0))
            false_positive += max(0, pred_counter[char] - gt_counter.get(char, 0))

        for char in gt_counter:
            false_negative += max(0, gt_counter[char] - pred_counter.get(char, 0))

    cer = total_char_errors / total_chars if total_chars > 0 else 0
    wer = total_word_errors / total_words if total_words > 0 else 0
    precision = true_positive / (true_positive + false_positive + 1e-8)
    recall = true_positive / (true_positive + false_negative + 1e-8)
    sequence_accuracy = correct_positions / total_positions

    return {
        "CER": cer,
        "SequenceAccuracy": sequence_accuracy,
        "WER": wer,
        "Precision": precision,
        "Recall": recall,
        "EditDistance": np.mean(edit_distances)
    }