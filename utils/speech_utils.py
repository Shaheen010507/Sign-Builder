from gtts import gTTS
import pygame
import os
import time

pygame.mixer.init()

def speak_text(text, lang='en'):
    filename = "temp.mp3"

    tts = gTTS(text=text, lang=lang)
    tts.save(filename)

    pygame.mixer.music.load(filename)
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        time.sleep(0.1)

    pygame.mixer.music.unload()
    os.remove(filename)