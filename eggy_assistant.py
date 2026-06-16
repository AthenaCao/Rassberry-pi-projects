import subprocess
import time
import soundfile as sf
from faster_whisper import WhisperModel
from kittentts import KittenTTS

WAV_INPUT = "/tmp/whisper_input.wav"
WAV_OUTPUT = "/tmp/bruno_reply.wav"
RECORD_SECONDS = "2"
OLLAMA_MODEL = "smollm2"
VOICE = "Bruno"

print("Loading Whisper...")
whisper_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

print("Loading Bruno...")
tts = KittenTTS("KittenML/kitten-tts-mini-0.8")

def clean_reply(text):
    text = text.replace("*", "")
    return " ".join(text.split()).strip()

def record_audio():
    return subprocess.run(
        ["arecord", "-d", RECORD_SECONDS, "-f", "cd", WAV_INPUT],
        capture_output=True,
        text=True
    )

def transcribe_audio():
    segments, info = whisper_model.transcribe(
        WAV_INPUT,
        language="en",
        beam_size=1
    )

    full_text = []
    for segment in segments:
        text = segment.text.strip()
        if text:
            full_text.append(text)

    final_text = " ".join(full_text).strip()
    return final_text, info

def ask_ollama(prompt):
    short_prompt = f"""You are Bruno, a concise cheerful voice assistant.
Reply in one short sentence  under 10 words unless otherwise.
Do not ask follow-up questions unless necessary.

User: {prompt}
Assistant:"""

    result = subprocess.run(
        ["ollama", "run", OLLAMA_MODEL, short_prompt],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        return ""

    return result.stdout.strip()

import sounddevice as sd

def speak(text):
    if not text:
        return 0.0, 0.0

    t_gen_start = time.time()
    audio = tts.generate(text, voice=VOICE)
    t_gen_end = time.time()

    sd.play(audio, 24000)
    sd.wait()
    t_play_end = time.time()

    gen_time = t_gen_end - t_gen_start
    play_time = t_play_end - t_gen_end
    return gen_time, play_time

print("Ready. Press Enter to record, or type quit to exit.")

while True:
    cmd = input("> ").strip().lower()
    if cmd in {"quit", "exit"}:
        break

    print("Recording...")
    t1 = time.time()
    record_result = record_audio()
    t2 = time.time()

    if record_result.returncode != 0:
        print("Recording failed.")
        if record_result.stderr:
            print(record_result.stderr.strip())
        continue

    print("Transcribing...")
    user_text, info = transcribe_audio()
    t3 = time.time()

    print(f"Detected language: {info.language} probability: {info.language_probability:.3f}")

    if not user_text:
        print("No speech recognized. Try speaking louder or closer to the mic.")
        print(f"[timing] record={t2-t1:.2f}s transcribe={t3-t2:.2f}s")
        continue

    print("You said:", user_text)

    print("Thinking...")
    reply = ask_ollama(user_text)
    t4 = time.time()

    reply = clean_reply(reply)

    if not reply:
        print("Ollama returned no reply.")
        print(f"[timing] record={t2-t1:.2f}s transcribe={t3-t2:.2f}s ollama={t4-t3:.2f}s")
        continue

    print("Ollama:", reply)

    print("Speaking...")
    tts_gen, tts_play = speak(reply)
    t5 = time.time()

    print(
        f"[timing] record={t2-t1:.2f}s "
        f"transcribe={t3-t2:.2f}s "
        f"ollama={t4-t3:.2f}s "
        f"tts={tts_gen + tts_play:.2f}s " 
        f"total={t5-t1:.2f}s"
    )
