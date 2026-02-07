import cv2
import os

# input folders
REAL_VIDEOS = "D:\\IEEE_MODEL_ARENA\\archive\\train\\fake"
FAKE_VIDEOS = "D:\\IEEE_MODEL_ARENA\\archive\\train\\real"

# output folders
REAL_OUTPUT = "D:\\IEEE_MODEL_ARENA\\images\\frames_real"
FAKE_OUTPUT = "D:\\IEEE_MODEL_ARENA\\images\\frames_fake"

os.makedirs(REAL_OUTPUT, exist_ok=True)
os.makedirs(FAKE_OUTPUT, exist_ok=True)

FRAME_SKIP = 10   # take 1 frame every 10 frames


def extract_from_folder(video_folder, save_folder, label_name):

    for video in os.listdir(video_folder):

        video_path = os.path.join(video_folder, video)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print("Cannot open:", video)
            continue

        frame_count = 0
        saved_count = 0

        print("Processing", label_name, "video:", video)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % FRAME_SKIP == 0:
                save_name = f"{video}_{saved_count}.jpg"
                save_path = os.path.join(save_folder, save_name)
                cv2.imwrite(save_path, frame)
                saved_count += 1

            frame_count += 1

        cap.release()


# extract real and fake
extract_from_folder(REAL_VIDEOS, REAL_OUTPUT, "REAL")
extract_from_folder(FAKE_VIDEOS, FAKE_OUTPUT, "FAKE")

print("DONE extracting frames!")
