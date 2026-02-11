import os
import torch
import torch.nn as nn
from PIL import Image
import gradio as gr
import numpy as np
import open_clip
from .config import DEVICE, OUTPUT_DIR, SELECTED_STYLE_IDS, NUM_CLASSES, get_label_maps
from .model import ClipStyleClassifier


def load_model(ckpt_path: str) -> ClipStyleClassifier:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = ClipStyleClassifier()

    sd = torch.load(ckpt_path, map_location="cpu")
    state = sd.get("model_state_dict", sd)
    model.load_state_dict(state, strict=True)

    model.to(DEVICE)
    model.eval()
    print(f"Loaded checkpoint: {ckpt_path}")
    return model



CKPT_PATH = os.path.join(OUTPUT_DIR, "finetune_last1_best.pt")
model = load_model(CKPT_PATH)
id2label, _ = get_label_maps()

#id2label = {i: f"Class {i}" for i in range(NUM_CLASSES)}
#model = ClipStyleClassifier().to(DEVICE)
#model.eval()

content_prompts = [
    "a portrait painting",
    "a nude painting",
    "a partially nude figure painting",
    "an interior scene painting",
    "a genre scene painting",
    "a landscape painting",
    "a cityscape painting",
    "a seascape painting",
    "an animal painting",
    "a still life painting"
]

with torch.no_grad():
    tokenized = open_clip.tokenize(content_prompts).to(DEVICE)
    _text_embs = model.clip.encode_text(tokenized)
    _text_embs = _text_embs / _text_embs.norm(dim=-1, keepdim=True)
    CONTENT_TEXT_EMBS = _text_embs



def classify_image(image):
    if image is None:
        return "Please upload an image."

    image_tensor = (
        model.preprocess(image.convert("RGB"))
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():
        logits = model(image_tensor)
        img_emb = model.clip.encode_image(image_tensor)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

        sims = (img_emb @ CONTENT_TEXT_EMBS.t()).squeeze(0)
        content_probs = torch.softmax(sims * 100.0, dim=0)

    probs = torch.softmax(logits, dim=1).squeeze(0)

    top3_probs, top3_indices = torch.topk(probs, k=3)

    top3_probs = top3_probs.cpu().numpy()
    top3_indices = top3_indices.cpu().numpy()

    top1_idx = top3_indices[0]
    top1_prob = top3_probs[0]

    result = f"**Primary prediction:** {id2label[top1_idx]} ({top1_prob:.2%})\n\n"
    result += "**Top 3 ranked predictions:**\n"

    for rank, (idx, prob) in enumerate(zip(top3_indices, top3_probs), start=1):
        result += f"{rank}. {id2label[idx]} — {prob:.2%}\n"

    # zero-shot content classification
    c_idx = torch.argmax(content_probs).item()
    result += f"\n**Content:** {content_prompts[c_idx]}"

    return result


if __name__ == "__main__":
    demo = gr.Interface(
        fn=classify_image,
        inputs=gr.Image(type="pil", label="Upload artwork"),
        outputs=gr.Markdown(label="Classification Result"),
        title="Artwork style/period classifier",
        description="Upload an artwork to classify its artistic style/period using a fine-tuned CLIP model. \n \n The model predicts one of the following styles: Baroque, Cubism, Impressionism, Minimalism, Pop Art, Realism, Romanticism, Symbolism, Pointillism, Early Renaissance."
    )
    demo.launch(share=True)
