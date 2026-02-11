import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from .config import DEVICE, BATCH_SIZE_FROZEN, RANDOM_SEED, OUTPUT_DIR, SELECTED_STYLE_IDS, set_seed, NUM_WORKERS, NUM_CLASSES, get_label_maps
from .data import get_filtered_dataset, split_random, split_by_artist
from .model import ClipStyleClassifier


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


def evaluate(model, loader, device, num_classes: int):
    model.eval()
    all_labels, all_preds = [], []
    all_logits = []
    use_amp = (device == "cuda")

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].long().to(device, non_blocking=True)

            with autocast("cuda", enabled=use_amp):
                logits = model(images)

            preds = logits.argmax(dim=1)

            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_logits.append(logits.cpu().float().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    all_logits = np.concatenate(all_logits, axis=0)

    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    top3 = top_k_accuracy_score(
        all_labels, all_logits, k=3, labels=list(range(num_classes))
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "top3_accuracy": top3,
        "labels": all_labels,
        "preds": all_preds,
    }



def plot_confusion_matrix(cm, labels, out_path):
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=90)
    plt.yticks(tick_marks, labels)
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def eval_model():
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoint")
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Checkpoint filename or path (e.g. frozen_best.pt)",
    )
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
        default=BATCH_SIZE_FROZEN,
    )
    args = parser.parse_args()

    set_seed(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ckpt_path = args.ckpt
    if not os.path.isabs(ckpt_path) and not os.path.exists(ckpt_path):
        candidate = os.path.join(OUTPUT_DIR, ckpt_path)
        if os.path.exists(candidate):
            ckpt_path = candidate

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    print(f"Split strategy: {args.split}")
    print(f"Batch size: {args.batch_size}")
    print(f"Device: {DEVICE}")

    print("Loading dataset...")
    full_dataset = get_filtered_dataset()

    if args.split == "random":
        _, test_dataset = split_random(full_dataset)
    else:
        _, test_dataset = split_by_artist(full_dataset)

    print(f"Test size: {len(test_dataset)}")

    model = ClipStyleClassifier()

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    preprocess = model.preprocess
    test_ds = WikiArtDataset(test_dataset, preprocess)

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )

    metrics = evaluate(
        model,
        test_loader,
        DEVICE,
        num_classes=NUM_CLASSES,
    )

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Top-3 Accuracy: {metrics['top3_accuracy']:.4f}")

    cm = confusion_matrix(
        metrics["labels"],
        metrics["preds"],
        labels=list(range(NUM_CLASSES)),
    )

    id2label, _ = get_label_maps()
    label_names = [id2label[i] for i in range(NUM_CLASSES)]

    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plot_confusion_matrix(cm, label_names, cm_path)
    print(f"Saved confusion matrix to {cm_path}")

    report = classification_report(
        metrics["labels"],
        metrics["preds"],
        labels=list(range(NUM_CLASSES)),
        target_names=label_names,
        zero_division=0,
    )

    report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Macro F1: {metrics['macro_f1']:.4f}\n")
        f.write(f"Top-3 Accuracy: {metrics['top3_accuracy']:.4f}\n\n")
        f.write(report)

    print(f"Saved classification report to {report_path}")



if __name__ == "__main__":
    eval_model()
