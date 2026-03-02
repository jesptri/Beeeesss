import torch
import pandas as pd
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm

MODEL_PATH = ...
TEST_IMAGES_DIR = "data/test/"
SUBMISSION_FILE = "submission_folder/submission_0.csv"
BATCH_SIZE = 32
NUM_CLASSES = 50

# --- DATASET DE TEST ---
class AndrenaTestDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.image_filenames = sorted(os.listdir(image_dir), 
                                      key=lambda x: int(x.split('.')[0]))
        self.transform = transform

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_name = self.image_filenames[idx]
        img_id = int(img_name.split('.')[0])
        path = os.path.join(self.image_dir, img_name)
        image = Image.open(path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        return img_id, image

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def generate_submission():
    device = torch.device("cpu")
    
    print("Initialisation d'un modèle vierge pour test...")
    model = timm.create_model('mobilenetv3_small_100', pretrained=False, num_classes=50)
    model.to(device)
    model.eval()

    test_dataset = AndrenaTestDataset(TEST_IMAGES_DIR, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    results = []

    print("Démarrage de l'inférence sur CPU...")
    with torch.no_grad():
        for ids, images in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            for i in range(len(ids)):
                results.append({"id": ids[i].item(), "label": predicted[i].item()})

    df = pd.DataFrame(results)
    df = df.sort_values(by="id")
    df.to_csv(SUBMISSION_FILE, index=False)
    print(f"Fichier {SUBMISSION_FILE} généré avec succès !")

if __name__ == "__main__":
    generate_submission()