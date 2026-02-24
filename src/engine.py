import torch
from tqdm import tqdm
from config.config import DEVICE
from src.utils import decode, compute_metrics

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for imgs, labels, texts in tqdm(loader):
        imgs = imgs.to(DEVICE)

        preds = model(imgs)

        input_lengths = torch.full(
            (imgs.size(0),), preds.size(1),
            dtype=torch.long, device=DEVICE
        )

        target_lengths = torch.tensor(
            [len(l) for l in labels],
            dtype=torch.long, device=DEVICE
        )

        targets = torch.cat(labels).to(DEVICE)

        loss = criterion(
            preds.permute(1,0,2), # (T, B, C) - CTC loss calculation expect in this format
            targets,
            input_lengths,
            target_lengths
        )

        decoded = decode(preds)

        optimizer.zero_grad()
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()

        total_loss += loss.item()

        for pred, gt in zip(decoded, texts):
            if pred == gt:
                correct += 1
            total += 1

    return total_loss / len(loader), correct / total


def evaluate(model, loader):
    model.eval()
    all_preds, all_gts = [], []

    with torch.no_grad():
        for imgs, _, texts in loader:
            imgs = imgs.to(DEVICE)
            preds = model(imgs)
            decoded = decode(preds)

            all_preds.extend(decoded)
            all_gts.extend(texts)

    metrics = compute_metrics(all_preds, all_gts)
    accuracy = sum(p == g for p, g in zip(all_preds, all_gts)) / len(all_preds)
    return accuracy, metrics