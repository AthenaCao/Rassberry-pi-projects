import sounddevice as sd
import queue
import json
from vosk import Model, KaldiRecognizer
import os

q = queue.Queue()
model = Model("vosk-model")
rec = KaldiRecognizer(model, 16000)

def callback(indata, frames, time, status):
    q.put(bytes(indata))

with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                       channels=1, callback=callback):
    print("🎤 Speak to Eggy...")
    while True:
        data = q.get()
        if rec.AcceptWaveform(data):
            result = json.loads(rec.Result())
            text = result["text"].strip().lower()
            if text:
                print("🧠 Heard:", text)
                if "weather" in text:
                    os.system("espeak -v en-sc 'Weather? Probably rainin again, aye?'")
                elif "time" in text:
                    os.system("espeak -v en-sc 'Time? It’s always tea time for me.'")
                elif "hello" in text or "hi" in text:
                    os.system("espeak -v en-sc 'Oh, hi there! Ye finally spoke tae me!'")
                else:
                    os.system(f"espeak -v en-sc 'I heard ye say: {text}'")
