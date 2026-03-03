import os

import pandas as pd
import timm
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ── Config ───────────────────────────────────────────────────────────────────
TEST_DIR = "data_balanced/test"
SAVE_PATH = "models/best_model.pth"
SUBMISSION_PATH = "submission_folder/submission.csv"
NUM_CLASSES = 50
BATCH_SIZE = 32
WORKERS = 2

# ── Transforms ───────────────────────────────────────────────────────────────
val_tf = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


# ── Dataset ──────────────────────────────────────────────────────────────────
class TestDataset(Dataset):
    def __init__(self, img_dir, transform):
        self.files = sorted(os.listdir(img_dir), key=lambda x: int(x.split(".")[0]))
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        img = Image.open(os.path.join(self.img_dir, name)).convert("RGB")
        return int(name.split(".")[0]), self.transform(img)


# ── Inference ────────────────────────────────────────────────────────────────
def generate_submission():
    model = timm.create_model(
        "resnet50.a1_in1k", pretrained=False, num_classes=NUM_CLASSES
    )
    checkpoint = torch.load(SAVE_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to("cpu")
    loader = DataLoader(
        TestDataset(TEST_DIR, val_tf), batch_size=BATCH_SIZE, num_workers=WORKERS
    )
    results = []
    with torch.no_grad():
        for ids, imgs in tqdm(loader, desc="Generating predictions", total=len(loader)):
            preds = model(imgs.to("cpu")).argmax(1).cpu().tolist()
            results += [{"id": i, "label": p} for i, p in zip(ids.tolist(), preds)]
    os.makedirs(os.path.dirname(SUBMISSION_PATH), exist_ok=True)
    pd.DataFrame(results).sort_values("id").to_csv(SUBMISSION_PATH, index=False)
    print(f"Submission saved: {SUBMISSION_PATH} ({len(results)} predictions)")


if __name__ == "__main__":
    generate_submission()
