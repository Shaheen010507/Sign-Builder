import cv2
import os
import numpy as np
import mediapipe as mp
import time

# =========================================================
# SETTINGS
# =========================================================

DATA_DIR = "data"

labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

samples_per_class = 300

# =========================================================
# CREATE DATA FOLDERS
# =========================================================

os.makedirs(DATA_DIR, exist_ok=True)

for label in labels:
    os.makedirs(os.path.join(DATA_DIR, label), exist_ok=True)

# =========================================================
# MEDIAPIPE
# =========================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# =========================================================
# START COLLECTION
# =========================================================

for label in labels:

    count = 0

    print(f"\nCollecting data for: {label}")

    # Wait before collecting
    start_time = time.time()

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        # Countdown
        elapsed = int(time.time() - start_time)

        countdown = max(0, 5 - elapsed)

        cv2.putText(
            frame,
            f"Show Gesture: {label}",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 255),
            3
        )

        cv2.putText(
            frame,
            f"Starting in: {countdown}",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.imshow("Data Collection", frame)

        if countdown == 0:
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            exit()

    # Collect Samples
    while count < samples_per_class:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                landmarks = []

                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                # Save landmarks
                np.save(
                    os.path.join(
                        DATA_DIR,
                        label,
                        f"{count}.npy"
                    ),
                    np.array(landmarks)
                )

                count += 1

                # Draw landmarks
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(
                        color=(0,255,0),
                        thickness=2,
                        circle_radius=2
                    ),
                    mp_draw.DrawingSpec(
                        color=(255,255,255),
                        thickness=2
                    )
                )

        # Display Info
        cv2.putText(
            frame,
            f"Collecting: {label}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0,255,255),
            3
        )

        cv2.putText(
            frame,
            f"Samples: {count}/{samples_per_class}",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0,255,0),
            3
        )

        cv2.putText(
            frame,
            "Press Q to Quit",
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0,0,255),
            2
        )

        cv2.imshow("Data Collection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            exit()

print("\nData collection completed.")

cap.release()
cv2.destroyAllWindows()
