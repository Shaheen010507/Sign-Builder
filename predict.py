import cv2
import numpy as np
import tensorflow as tf
from collections import deque, Counter
from utils.hand_utils import extract_landmarks
from utils.speech_utils import speak_text
import mediapipe as mp
import time

model = tf.keras.models.load_model("models/sign_model.h5")

labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

mp_draw = mp.solutions.drawing_utils

history = deque(maxlen=15)

sentence = ""
last_prediction = ""
last_spoken_time = 0
cooldown = 2

confidence_threshold = 0.80

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    landmarks, hand_landmarks = extract_landmarks(frame)

    status = "Waiting"

    if landmarks:

        status = "Detecting"

        prediction = model.predict(
            np.expand_dims(landmarks, axis=0),
            verbose=0
        )

        confidence = np.max(prediction)
        class_id = np.argmax(prediction)

        predicted_letter = labels[class_id]

        history.append(predicted_letter)

        smoothed_prediction = Counter(history).most_common(1)[0][0]

        if confidence > confidence_threshold:

            current_time = time.time()

            if (
                smoothed_prediction != last_prediction
                or current_time - last_spoken_time > cooldown
            ):

                sentence += smoothed_prediction
                last_prediction = smoothed_prediction
                last_spoken_time = current_time

                speak_text(smoothed_prediction)

        cv2.putText(frame,
                    f"{smoothed_prediction} ({confidence:.2f})",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    (0, 255, 0),
                    3)

        if hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp.solutions.hands.HAND_CONNECTIONS
            )

    cv2.putText(frame,
                f"Sentence: {sentence}",
                (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2)

    cv2.putText(frame,
                f"Status: {status}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2)

    cv2.imshow("AI Sign Language Translator", frame)

    key = cv2.waitKey(1)

    if key == ord('c'):
        sentence = ""

    elif key == ord('s'):
        with open("output/recognized_text.txt", "w") as f:
            f.write(sentence)

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()