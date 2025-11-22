"""
Sound Utilities
---------------
Provides:
- play_alert(): plays a short alert sound
- init_tts(): initializes text-to-speech (pyttsx3)
"""

import os
import threading

try:
    import pygame
    pygame.mixer.init()
    AUDIO_AVAILABLE = True
except Exception:
    AUDIO_AVAILABLE = False

import pyttsx3

# ---------------------------------------------------------
# Text To Speech
# ---------------------------------------------------------

engine = None

def init_tts():
    global engine
    if engine is None:
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 170)
        except Exception:
            engine = None


def speak(text):
    if engine is None:
        init_tts()
    if engine:
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception:
            print("TTS error:", text)


# ---------------------------------------------------------
# Play Alert Sound
# ---------------------------------------------------------

def _thread_play(sound_path):
    """Internal thread target."""
    try:
        if AUDIO_AVAILABLE and os.path.exists(sound_path):
            pygame.mixer.music.load(sound_path)
            pygame.mixer.music.play()
        else:
            print("🔔 ALERT:", sound_path)
    except Exception as e:
        print("Sound error:", e)


def play_alert(sound_path="alert.wav"):
    """
    Play alert sound without blocking the main thread.
    If pygame/audio not available, prints fallback message.
    """
    t = threading.Thread(target=_thread_play, args=(sound_path,), daemon=True)
    t.start()
