import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque, Counter
import time
import threading
from wordfreq import zipf_frequency

# ------------------ WORDS ------------------

with open("words.txt", "r") as f:
    WORDS = [word.strip().upper() for word in f.readlines()]

# ------------------ WINDOW ------------------

root = tk.Tk()
root.title("AI Sign Language Translator")
root.geometry("1200x750")
root.configure(bg="#0f172a")

# ------------------ MODEL ------------------

model = tf.keras.models.load_model("models/sign_model.h5")
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# ------------------ MEDIAPIPE ------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ------------------ VARIABLES ------------------

camera_running = False
sentence = ""
history = deque(maxlen=15)

last_prediction = ""
last_spoken_time = 0
cooldown = 2

confidence_threshold = 0.80

# ------------------ TITLE ------------------

title = tk.Label(
    root,
    text="AI SIGN LANGUAGE TRANSLATOR",
    font=("Helvetica", 28, "bold"),
    fg="white",
    bg="#0f172a"
)
title.pack(pady=15)

# ------------------ MAIN FRAME ------------------

main_frame = tk.Frame(root, bg="#0f172a")
main_frame.pack(fill="both", expand=True)

# ------------------ CAMERA FRAME ------------------

camera_frame = tk.Frame(
    main_frame,
    bg="#111827",
    bd=3,
    relief="ridge"
)

camera_frame.place(x=20, y=20, width=700, height=500)

camera_label = tk.Label(camera_frame, bg="black")
camera_label.pack(fill="both", expand=True)

# ------------------ PREDICTION PANEL ------------------

prediction_frame = tk.Frame(
    main_frame,
    bg="#111827",
    bd=3,
    relief="ridge"
)

prediction_frame.place(x=760, y=20, width=380, height=220)

prediction_title = tk.Label(
    prediction_frame,
    text="PREDICTION",
    font=("Helvetica", 20, "bold"),
    bg="#111827",
    fg="#38bdf8"
)

prediction_title.pack(pady=10)

prediction_text = tk.Label(
    prediction_frame,
    text="-",
    font=("Helvetica", 80, "bold"),
    bg="#111827",
    fg="#4ade80"
)

prediction_text.pack()

confidence_label = tk.Label(
    prediction_frame,
    text="Confidence: 0%",
    font=("Helvetica", 18),
    bg="#111827",
    fg="white"
)

confidence_label.pack()

# ------------------ SENTENCE FRAME ------------------

sentence_frame = tk.Frame(
    main_frame,
    bg="#111827",
    bd=3,
    relief="ridge"
)

sentence_frame.place(x=760, y=270, width=380, height=250)

sentence_title = tk.Label(
    sentence_frame,
    text="SENTENCE OUTPUT",
    font=("Helvetica", 20, "bold"),
    bg="#111827",
    fg="#c084fc"
)

sentence_title.pack(pady=10)

sentence_label = tk.Label(
    sentence_frame,
    text="",
    wraplength=340,
    justify="left",
    font=("Helvetica", 28, "bold"),
    bg="#111827",
    fg="#4ade80"
)

sentence_label.pack(pady=20)

# ------------------ STATUS ------------------

status_label = tk.Label(
    root,
    text="Status: Waiting",
    font=("Helvetica", 18, "bold"),
    fg="yellow",
    bg="#0f172a"
)

status_label.pack(pady=10)

# ------------------ SUGGESTION FRAME ------------------

suggestion_frame = tk.Frame(
    sentence_frame,
    bg="#111827"
)

suggestion_frame.pack(pady=10)

suggestion_buttons = []

def show_suggestions():

    for btn in suggestion_buttons:
        btn.destroy()

    suggestion_buttons.clear()

    suggestions = get_suggestions(sentence)

    for word in suggestions:

        btn = tk.Button(
            suggestion_frame,
            text=word,
            font=("Helvetica", 13, "bold"),
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=8,
            cursor="hand2",
            command=lambda w=word: use_suggestion(w)
        )

        btn.pack(side="left", padx=5)

        suggestion_buttons.append(btn)

def use_suggestion(word):

    global sentence

    words = sentence.split(" ")

    words[-1] = word

    sentence = " ".join(words) + " "

    sentence_label.config(text=sentence)

    show_suggestions()

# ------------------ BUTTONS ------------------

button_frame = tk.Frame(root, bg="#0f172a")
button_frame.pack(pady=20)

style = ttk.Style()
style.theme_use("clam")

style.configure(
    "TButton",
    font=("Helvetica", 14),
    padding=10
)

# ------------------ KEYBOARD SHORTCUTS ------------------

def add_space(event=None):

    global sentence

    sentence += " "

    sentence_label.config(text=sentence)

    show_suggestions()

def delete_last(event=None):

    global sentence

    sentence = sentence[:-1]

    sentence_label.config(text=sentence)

    show_suggestions()

root.bind("<space>", add_space)

root.bind("<BackSpace>", delete_last)

# ------------------ CAMERA ------------------

cap = cv2.VideoCapture(0)

def extract_landmarks(frame):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            landmarks = []

            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            return landmarks, hand_landmarks

    return None, None

# ------------------ SUGGESTIONS ------------------

def get_suggestions(text):

    current_word = text.split(" ")[-1]

    if current_word == "":
        return []

    matches = []

    for word in WORDS:

        if word.startswith(current_word):
            score = zipf_frequency(word.lower(), 'en')

            matches.append((word, score))

    matches.sort(key=lambda x: x[1], reverse=True)

    return [w[0] for w in matches[:5]]

# ------------------ UPDATE CAMERA ------------------

def update_camera():

    global sentence
    global last_prediction
    global last_spoken_time

    if camera_running:

        ret, frame = cap.read()

        if ret:

            frame = cv2.flip(frame, 1)

            landmarks, hand_landmarks = extract_landmarks(frame)

            if landmarks:

                status_label.config(
                    text="Status: Detecting Hand",
                    fg="#4ade80"
                )

                status_label.config(
                    text="Status: Waiting",
                    fg="yellow"
                )

                status_label.config(
                    text="Status: Speaking",
                    fg="#38bdf8"
                )

                prediction = model.predict(
                    np.expand_dims(landmarks, axis=0),
                    verbose=0
                )

                confidence = np.max(prediction)
                class_id = np.argmax(prediction)

                predicted_letter = labels[class_id]

                history.append(predicted_letter)

                smoothed_prediction = Counter(
                    history
                ).most_common(1)[0][0]

                if confidence > confidence_threshold:

                    current_time = time.time()

                    if (
                        smoothed_prediction != last_prediction
                        or current_time - last_spoken_time > cooldown
                    ):

                        sentence += smoothed_prediction

                        last_prediction = smoothed_prediction
                        last_spoken_time = current_time

                prediction_text.config(
                    text=smoothed_prediction
                )

                confidence_label.config(
                    text=f"Confidence: {confidence:.2f}"
                )

                sentence_label.config(text=sentence)
                show_suggestions()

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            else:

                status_label.config(
                    text="Status: Waiting",
                    fg="yellow"
                )

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            img = Image.fromarray(rgb)

            img = img.resize((700, 500))

            imgtk = ImageTk.PhotoImage(image=img)

            camera_label.imgtk = imgtk
            camera_label.configure(image=imgtk)

        camera_label.after(10, update_camera)

root.bind("<space>", lambda e: add_space())

def add_space():

    global sentence

    sentence += " "

    sentence_label.config(text=sentence)

    show_suggestions()

# ------------------ BUTTON FUNCTIONS ------------------

def start_camera():

    global camera_running

    camera_running = True

    update_camera()

def stop_camera():

    global camera_running

    camera_running = False

def clear_text():

    global sentence

    sentence = ""

    sentence_label.config(text="")

    show_suggestions()

def exit_app():

    cap.release()
    root.destroy()

# ------------------ BUTTONS ------------------

start_btn = ttk.Button(
    button_frame,
    text="Start Camera",
    command=start_camera
)

start_btn.grid(row=0, column=0, padx=20)

stop_btn = ttk.Button(
    button_frame,
    text="Stop Camera",
    command=stop_camera
)

stop_btn.grid(row=0, column=1, padx=20)

clear_btn = ttk.Button(
    button_frame,
    text="Clear Text",
    command=clear_text
)

clear_btn.grid(row=0, column=2, padx=20)

exit_btn = ttk.Button(
    button_frame,
    text="Exit",
    command=exit_app
)

exit_btn.grid(row=0, column=3, padx=20)

# ------------------ RUN ------------------

root.mainloop()
