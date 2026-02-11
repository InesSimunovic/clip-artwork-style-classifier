import os
import random
import numpy as np
import torch
import json


SELECTED_STYLE_IDS = [
    4,   # Baroque
    7,   # Cubism
    12,  # Impressionism
    14,  # Minimalism
    19,  # Pop Art
    21,  # Realism
    23,  # Romanticism
    24,  # Symbolism
    18,  # Pointillism
    8,   # Early Renaissance
]

NUM_CLASSES = len(SELECTED_STYLE_IDS)

STYLE_NAMES = [
    "Baroque",             
    "Cubism",              
    "Impressionism",       
    "Minimalism",          
    "Pop Art",             
    "Realism",             
    "Romanticism",         
    "Symbolism",           
    "Pointillism",         
    "Early Renaissance",
]


CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"

BATCH_SIZE_FROZEN = 128
BATCH_SIZE_FINETUNE = 64
NUM_WORKERS = 4
TEST_SIZE = 0.2
RANDOM_SEED = 42
OUTPUT_DIR = "artifacts"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_label_maps():
    id2label = {i: name for i, name in enumerate(STYLE_NAMES)}
    label2id = {name: i for i, name in id2label.items()}
    return id2label, label2id

def save_labels(path, label2id=None, id2label=None):
    data = {}
    if label2id is not None:
        data['label2id'] = label2id
    if id2label is not None:
        data['id2label'] = id2label
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def load_labels(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('label2id'), data.get('id2label')

