import torch
import torch.nn as nn
from typing import Optional
import open_clip
from .config import DEVICE, NUM_CLASSES


class ClipStyleClassifier(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.device = DEVICE

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        self.clip = model.to(self.device)
        self.preprocess = preprocess

        self.embed_dim = 512
        self.classifier = nn.Linear(self.embed_dim, num_classes).to(self.device)

    def freeze_clip(self):
        for p in self.clip.parameters():
            p.requires_grad = False
        for p in self.classifier.parameters():
            p.requires_grad = True

    def unfreeze_last_vision_blocks(self, n: int = 1):
        for p in self.clip.parameters():
            p.requires_grad = False

        blocks = self.clip.visual.transformer.resblocks
        for block in blocks[-n:]:
            for p in block.parameters():
                p.requires_grad = True

        for p in self.classifier.parameters():
            p.requires_grad = True

    def forward(self, images):
        images = images.to(self.device)
        feats = self.clip.encode_image(images)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return self.classifier(feats)
        


if __name__ == "__main__":
    # test
    model = ClipStyleClassifier()
    model.unfreeze_last_vision_blocks(1)

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    print("Trainable parameters after unfreeze_last_vision_blocks(1):")
    for n in trainable:
        print(n)

