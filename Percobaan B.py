import os
import pickle
import mediapipe as mp
import cv2

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)

DATA_DIR = 'C:\\Users\\THINKPAD\\Documents\\SMT5\\kontrol\\DATA'

data = []
labels = []

for dir_ in os.listdir(DATA_DIR):
    for img_path in os.listdir(os.path.join(DATA_DIR, dir_)):

        data_aux = []   # <-- HARUS LIST KOSONG

        img_path_full = os.path.join(DATA_DIR, dir_, img_path)
        img = cv2.imread(img_path_full)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = hands.process(img)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                x_list = []
                y_list = []

                # Ambil semua koordinat dulu
                for landmark in hand_landmarks.landmark:
                    x_list.append(landmark.x)
                    y_list.append(landmark.y)

                # Normalisasi
                for landmark in hand_landmarks.landmark:
                    data_aux.append(landmark.x - min(x_list))
                    data_aux.append(landmark.y - min(y_list))

                data.append(data_aux)
                labels.append(dir_)

# Simpan pickle
with open('C:\\Users\\THINKPAD\\Documents\\SMT5\\kontrol\\DATA.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)