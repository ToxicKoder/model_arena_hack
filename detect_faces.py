import cv2
import os
from tqdm import tqdm

# paths
REAL_FRAMES = "D:\\IEEE_MODEL_ARENA\\images\\frames_real"
FAKE_FRAMES = "D:\\IEEE_MODEL_ARENA\\images\\frames_fake"

REAL_FACES = "D:\\IEEE_MODEL_ARENA\\images\\faces_real"
FAKE_FACES = "D:\\IEEE_MODEL_ARENA\\images\\faces_fake"

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

os.makedirs(REAL_FACES, exist_ok=True)
os.makedirs(FAKE_FACES, exist_ok=True)

# load face detector
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


def extract_faces(input_folder, output_folder, label):

    images = os.listdir(input_folder)

    for img_name in tqdm(images, desc=f"Processing {label}"):

        img_path = os.path.join(input_folder, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(60, 60)
        )

        # save each detected face
        for i, (x, y, w, h) in enumerate(faces):

            face = img[y:y+h, x:x+w]
            face = cv2.resize(face, (128,128))

            save_name = f"{img_name}_{i}.jpg"
            save_path = os.path.join(output_folder, save_name)

            cv2.imwrite(save_path, face)


extract_faces(REAL_FRAMES, REAL_FACES, "REAL")
extract_faces(FAKE_FRAMES, FAKE_FACES, "FAKE")

print("FACE CROPPING DONE!")
