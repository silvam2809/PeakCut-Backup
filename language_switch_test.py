from pathlib import Path
import sys
import wave
import numpy as np
import sherpa_onnx

MODEL = Path("data/models/sherpa-onnx-whisper-tiny")
AUDIO_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("mixed-test.wav")
WINDOW_SECONDS = 6
STEP_SECONDS = 1
ALLOWED = {"pt", "en"}

with wave.open(str(AUDIO_FILE), "rb") as f:
    rate = f.getframerate()
    channels = f.getnchannels()
    raw = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    audio = raw.reshape(-1, channels).astype(np.float32).mean(axis=1) / 32768.0

duration = len(audio) / rate
print(f"\nFile: {AUDIO_FILE}")
print(f"Duration: {duration:.1f}s | Channels: {channels}")
print("Analyzing language windows...\n")

config = sherpa_onnx.SpokenLanguageIdentificationConfig(
    whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(
        encoder=str(MODEL / "tiny-encoder.int8.onnx"),
        decoder=str(MODEL / "tiny-decoder.int8.onnx"),
    ),
    num_threads=2,
    provider="cpu",
)
detector = sherpa_onnx.SpokenLanguageIdentification(config)

window = int(WINDOW_SECONDS * rate)
step = int(STEP_SECONDS * rate)
raw_results = []
starts = []

for start in range(0, len(audio) - window + 1, step):
    segment = audio[start:start + window]
    stream = detector.create_stream()
    stream.accept_waveform(sample_rate=rate, waveform=segment)
    language = detector.compute(stream)
    raw_results.append(language)
    starts.append(start / rate)

print("RAW DETECTIONS:")
for start, lang in zip(starts, raw_results):
    print(f"{start:5.1f}s - {start + WINDOW_SECONDS:5.1f}s  {lang}")

print("\nSTABILIZED RESULTS:")
stable = []

for i, current in enumerate(raw_results):
    neighbors = raw_results[max(0, i-1):min(len(raw_results), i+2)]
    votes = [x for x in neighbors if x in ALLOWED]
    result = "uncertain"

    if current in ALLOWED and votes.count(current) >= 2:
        result = current
    elif len(votes) >= 2:
        for candidate in ALLOWED:
            if votes.count(candidate) >= 2:
                result = candidate
                break

    stable.append(result)
    print(f"{starts[i]:5.1f}s - {starts[i] + WINDOW_SECONDS:5.1f}s  {result}")

print("\nLANGUAGE CHANGES:")
previous = None
for start, lang in zip(starts, stable):
    if lang != "uncertain" and lang != previous:
        print(f"{start:5.1f}s  -> {lang}")
        previous = lang

print("\nDone.")


