import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
import numpy as np
from tqdm import tqdm
from .config import DEVICE, BATCH_SIZE_FINETUNE, RANDOM_SEED, OUTPUT_DIR, SELECTED_STYLE_IDS, set_seed, get_label_maps, NUM_WORKERS, NUM_CLASSES
from .data import get_filtered_dataset, split_random, split_by_artist
from .model import ClipStyleClassifier
from . import model


class WikiArtDataset(Dataset):
    def __init__(self, hf_dataset, preprocess):
        self.hf_dataset = hf_dataset
        self.preprocess = preprocess

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        ex = self.hf_dataset[idx]
        image_tensor = self.preprocess(ex["image"].convert("RGB"))
        return {"image": image_tensor, "label": ex["label"]}


def train_epoch(model, train_loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0.0
    use_amp = (device == "cuda")

    for batch in tqdm(train_loader, desc="Training", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].long().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(train_loader)



def validate(model, val_loader, criterion, device, num_classes: int):
    model.eval()
    total_loss = 0.0
    all_labels, all_preds = [], []
    all_logits = []
    use_amp = (device == "cuda")

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating", leave=False):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].long().to(device, non_blocking=True)

            with autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=1)

            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_logits.append(logits.cpu().float().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    all_logits = np.concatenate(all_logits, axis=0)

    avg_loss = total_loss / len(val_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    top3_acc = top_k_accuracy_score(all_labels, all_logits, k=3, labels=list(range(num_classes)))

    return {"loss": avg_loss, "accuracy": accuracy, "macro_f1": macro_f1, "top3_accuracy": top3_acc}



def train():
    parser = argparse.ArgumentParser(
        description="Fine-tune CLIP classifier with last 1 vision transformer block + head"
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--split",
        type=str,
        choices=["random", "artist"],
        default="random",
        help="Dataset split strategy",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE_FINETUNE,
    )
    args = parser.parse_args()

    set_seed(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Device: {DEVICE}")
    print(f"Split strategy: {args.split}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")

    print("Loading dataset...")
    full_dataset = get_filtered_dataset()
    print(f"Filtered dataset size: {len(full_dataset)}")

    if args.split == "random":
        train_dataset, test_dataset = split_random(full_dataset)
    else:
        train_dataset, test_dataset = split_by_artist(full_dataset)

    print(f"Train size: {len(train_dataset)}")
    print(f"Test size: {len(test_dataset)}")

    print("Initializing model...")
    model = ClipStyleClassifier()
    model.unfreeze_last_vision_blocks(n=1)
    model.to(DEVICE)

    trainable_params = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"\nTrainable parameters ({len(trainable_params)}):")
    for name in trainable_params:
        print(f"  - {name}")

    preprocess = model.preprocess

    train_ds = WikiArtDataset(train_dataset, preprocess)
    test_ds = WikiArtDataset(test_dataset, preprocess)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )

    criterion = nn.CrossEntropyLoss()

    head_params = list(model.classifier.parameters())
    clip_params = [p for n, p in model.named_parameters() if "classifier" not in n and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {"params": head_params, "lr": 1e-3, "weight_decay": 1e-4},
        {"params": clip_params, "lr": 1e-5, "weight_decay": 1e-4},
    ])

    scaler = GradScaler(enabled=(DEVICE == "cuda"))

    best_val_acc = 0.0

    print(f"\nStarting fine-tuning for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            DEVICE,
        )
        print(f"Train Loss: {train_loss:.4f}")

        metrics = validate(
            model,
            test_loader,
            criterion,
            DEVICE,
            num_classes=NUM_CLASSES,
        )

        print(f"Val Loss: {metrics['loss']:.4f}")
        print(f"Val Accuracy: {metrics['accuracy']:.4f}")
        print(f"Val Macro F1: {metrics['macro_f1']:.4f}")
        print(f"Val Top-3 Accuracy: {metrics['top3_accuracy']:.4f}")

        if metrics["accuracy"] > best_val_acc:
            best_val_acc = metrics["accuracy"]
            checkpoint_path = os.path.join(OUTPUT_DIR, "finetune_last1_best.pt")

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_accuracy": metrics["accuracy"],
                    "val_macro_f1": metrics["macro_f1"],
                    "val_top3_accuracy": metrics["top3_accuracy"],
                    "selected_style_ids": SELECTED_STYLE_IDS,
                },
                checkpoint_path,
            )

            print(f"Best checkpoint saved to {checkpoint_path}")

    print("\nPartial fine-tuning completed!")


if __name__ == "__main__":
    train()
