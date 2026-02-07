import cv2
import torch
import torch.nn as nn
import os
import pandas as pd
from torchvision import transforms, datasets
from sklearn.metrics import accuracy_score, log_loss
from PIL import Image

# ---------------- PATHS ----------------
DATASET_DIR = r"D:\IEEE_MODEL_ARENA\dataset"
TEST_VIDEO_DIR = r"D:\IEEE_MODEL_ARENA\archive\test"
MODEL_PATH = r"D:\IEEE_MODEL_ARENA\model\learnt_model.pth"
OUTPUT_CSV = r"D:\IEEE_MODEL_ARENA\output\submission.csv"

IMG_SIZE = 128
FRAME_SKIP = 10
# ---------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])

# ---------------- MODEL ----------------
class DeepfakeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,16,3,padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*8*8,256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256,2)
        )
    def forward(self,x):
        return self.classifier(self.features(x))

model = DeepfakeCNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

softmax = nn.Softmax(dim=1)

print("Model Loaded!")

# ---------------- VALIDATION METRICS ----------------
print("\nCalculating validation metrics...")

val_dataset = datasets.ImageFolder(DATASET_DIR, transform=transform)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32)

all_labels = []
all_probs = []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        probs_fake = softmax(outputs)[:,0].cpu().numpy()

        all_labels.extend(labels.numpy())
        all_probs.extend(probs_fake)

preds = [1 if p>0.5 else 0 for p in all_probs]
true = [1 if l==0 else 0 for l in all_labels]

acc = accuracy_score(true, preds)
ll = log_loss(true, all_probs)

print(f"Validation Accuracy: {acc:.4f}")
print(f"Validation Log Loss: {ll:.4f}")

# ---------------- VIDEO PREDICTION ----------------
print("\nPredicting test videos...")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

results = []

for video_name in os.listdir(TEST_VIDEO_DIR):

    video_path = os.path.join(TEST_VIDEO_DIR, video_name)
    cap = cv2.VideoCapture(video_path)

    frame_count = 0
    probs_list = []

    print("Processing:", video_name)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % FRAME_SKIP == 0:

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x,y,w,h) in faces:
                face = frame[y:y+h, x:x+w]
                face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
                face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                face = Image.fromarray(face)      # ⭐ FIX HERE
                face = transform(face).unsqueeze(0).to(device)

                with torch.no_grad():
                    output = model(face)
                    prob_fake = softmax(output)[0][0].item()
                    probs_list.append(prob_fake)

        frame_count += 1

    cap.release()

    final_prob = sum(probs_list)/len(probs_list) if len(probs_list)>0 else 0.5
    final_label = 1 if final_prob > 0.5 else 0

    results.append([video_name, final_label, round(final_prob,4)])

# save csv
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
df = pd.DataFrame(results, columns=["filename","label","probability"])
df.to_csv(OUTPUT_CSV, index=False)

print("\nSaved predictions to:", OUTPUT_CSV)
