"""
Asistente de voz con Claude
============================
Requisitos:
    pip install anthropic openai-whisper pyaudio pyttsx3 pvporcupine

Variables de entorno necesarias:
    ANTHROPIC_API_KEY  → tu clave de la API de Anthropic
    PORCUPINE_KEY      → clave gratuita de Picovoice (para wake word)
                         Obtenela en: https://console.picovoice.ai/

Uso:
    python asistente_claude.py

    Decí la wake word configurada (por defecto "computer") para activar.
    Hablá tu pregunta. El asistente responde en voz.
    Decí "salir" o "chau" para terminar.
"""

import os
import sys
import time
import wave
import tempfile
import threading
import struct
import anthropic
import whisper
import pyttsx3
import pyaudio
import pvporcupine

# ─── Configuración ────────────────────────────────────────────────────────────

ANTHROPIC_API_KEY = "sk-ant-aqui-tu-clave"
PORCUPINE_KEY     = ""  # dejar vacío si no tenés

# Duración máxima de grabación después de detectar voz (segundos)
MAX_RECORD_SECONDS = 10

# Silencio necesario para cortar la grabación (segundos)
SILENCE_THRESHOLD  = 1.5

# Umbral de energía para detectar silencio (ajustar según el micrófono)
SILENCE_RMS = 500

# Modelo de Whisper: tiny | base | small | medium | large
WHISPER_MODEL = "base"

# Personalidad del asistente
SYSTEM_PROMPT = """Sos un asistente de voz inteligente llamado Claude.
Respondé de forma concisa y natural, como si hablaras con alguien.
Evitá listas, asteriscos o formato markdown en tus respuestas, ya que
el texto se va a leer en voz alta. Respondé siempre en el mismo idioma
que usó el usuario."""

# ─── Estado global ────────────────────────────────────────────────────────────

historial = []          # historial de la conversación
tts_engine = None       # motor de texto a voz
whisper_model = None    # modelo de reconocimiento de voz

# ─── Inicialización ───────────────────────────────────────────────────────────

def init_tts():
    """Inicializa el motor de texto a voz."""
    global tts_engine
    tts_engine = pyttsx3.init()
    tts_engine.setProperty("rate", 175)   # velocidad de habla
    tts_engine.setProperty("volume", 1.0)

    # Intentar seleccionar una voz en español
    voces = tts_engine.getProperty("voices")
    for voz in voces:
        if "spanish" in voz.name.lower() or "es_" in voz.id.lower():
            tts_engine.setProperty("voice", voz.id)
            break

def init_whisper():
    """Carga el modelo de Whisper."""
    global whisper_model
    print(f"[*] Cargando Whisper ({WHISPER_MODEL})...")
    whisper_model = whisper.load_model(WHISPER_MODEL)
    print("[✓] Whisper listo")

# ─── Audio ────────────────────────────────────────────────────────────────────

def calcular_rms(data):
    """Calcula la energía RMS de un bloque de audio."""
    count = len(data) // 2
    shorts = struct.unpack("%dh" % count, data)
    suma = sum(s * s for s in shorts)
    return (suma / count) ** 0.5 if count else 0

def grabar_audio(pa, sample_rate=16000, chunk=512):
    """
    Graba audio desde el micrófono hasta detectar silencio.
    Devuelve el path al archivo WAV temporal.
    """
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=sample_rate,
        input=True,
        frames_per_buffer=chunk,
    )

    print("[🎙] Escuchando... (hablá)")
    frames = []
    silencio_contador = 0
    limite_silencio = int(SILENCE_THRESHOLD * sample_rate / chunk)
    limite_frames   = int(MAX_RECORD_SECONDS * sample_rate / chunk)

    for _ in range(limite_frames):
        data = stream.read(chunk, exception_on_overflow=False)
        frames.append(data)
        rms = calcular_rms(data)

        if rms < SILENCE_RMS:
            silencio_contador += 1
            if silencio_contador >= limite_silencio:
                break
        else:
            silencio_contador = 0

    stream.stop_stream()
    stream.close()

    # Guardar en archivo temporal
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(pa.get_sample_size(pyaudio.paInt16))
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(frames))

    return tmp.name

# ─── Transcripción ────────────────────────────────────────────────────────────

def transcribir(audio_path):
    """Transcribe el audio usando Whisper."""
    resultado = whisper_model.transcribe(audio_path, fp16=False)
    os.unlink(audio_path)  # borrar archivo temporal
    texto = resultado["text"].strip()
    print(f"[👤] Vos dijiste: {texto}")
    return texto

# ─── Claude ───────────────────────────────────────────────────────────────────

def preguntar_claude(texto):
    """Envía el texto a Claude y devuelve la respuesta."""
    global historial

    historial.append({"role": "user", "content": texto})

    cliente = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    respuesta = cliente.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=historial,
    )

    contenido = respuesta.content[0].text
    historial.append({"role": "assistant", "content": contenido})

    # Limitar historial a los últimos 20 mensajes para no exceder tokens
    if len(historial) > 20:
        historial = historial[-20:]

    print(f"[🤖] Claude: {contenido}")
    return contenido

# ─── Hablar ───────────────────────────────────────────────────────────────────

def hablar(texto):
    """Convierte texto a voz."""
    tts_engine.say(texto)
    tts_engine.runAndWait()

# ─── Bucle principal ──────────────────────────────────────────────────────────

def main():
    if not ANTHROPIC_API_KEY:
        print("[!] Falta la variable ANTHROPIC_API_KEY")
        sys.exit(1)

    # Inicializar componentes
    init_tts()
    init_whisper()

    # Inicializar PyAudio
    pa = pyaudio.PyAudio()

    # Inicializar Porcupine para wake word
    if PORCUPINE_KEY:
        porcupine = pvporcupine.create(
            access_key=PORCUPINE_KEY,
            keywords=["computer"],  # wake word: "computer" (gratis)
        )
        usar_wake_word = True
        print("[✓] Wake word 'computer' activada")
    else:
        usar_wake_word = False
        print("[!] Sin clave de Porcupine. Presioná Enter para activar.")

    hablar("Hola, estoy listo. ¿En qué te puedo ayudar?")

    try:
        while True:
            # ── Esperar activación ──────────────────────────────────────────
            if usar_wake_word:
                print("\n[💤] Esperando wake word ('computer')...")
                stream_ww = pa.open(
                    rate=porcupine.sample_rate,
                    channels=1,
                    format=pyaudio.paInt16,
                    input=True,
                    frames_per_buffer=porcupine.frame_length,
                )
                detectado = False
                while not detectado:
                    pcm = stream_ww.read(porcupine.frame_length, exception_on_overflow=False)
                    pcm = struct.unpack_from("h" * porcupine.frame_length, pcm)
                    idx = porcupine.process(pcm)
                    if idx >= 0:
                        detectado = True
                        print("[🔔] Wake word detectada!")
                stream_ww.stop_stream()
                stream_ww.close()
            else:
                input("\n[→] Presioná Enter para hablar...")

            # ── Grabar y procesar ───────────────────────────────────────────
            audio_path = grabar_audio(pa)
            texto = transcribir(audio_path)

            if not texto:
                hablar("No te escuché. Intentá de nuevo.")
                continue

            # Comando de salida
            if any(p in texto.lower() for p in ["salir", "chau", "adiós", "adios", "exit"]):
                hablar("¡Hasta luego!")
                break

            # Obtener respuesta de Claude
            print("[⏳] Consultando a Claude...")
            respuesta = preguntar_claude(texto)
            hablar(respuesta)

    except KeyboardInterrupt:
        print("\n[*] Interrumpido por el usuario")
    finally:
        pa.terminate()
        if usar_wake_word and PORCUPINE_KEY:
            porcupine.delete()
        print("[*] Asistente cerrado")

if __name__ == "__main__":
    main()
