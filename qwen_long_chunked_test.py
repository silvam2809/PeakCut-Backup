"""Experimental chunked Qwen + Lingua run for longer recordings.

This is kept separate from qwen_pipeline_test.py so long-audio experiments do
not change the known short-recording pipeline.
"""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import soundfile as sf
import torch
from lingua import Language, LanguageDetectorBuilder
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

from qwen_pipeline_test import classify_words, group_segments


ROOT = Path(__file__).resolve().parent
CHUNK_SECONDS = 30.0
OVERLAP_SECONDS = 1.5


def _language_groups(text, fallback_language, detector):
    tokens = text.split()
    probe = [SimpleNamespace(text=t, start_time=i * 0.20, end_time=i * 0.20 + 0.15)
             for i, t in enumerate(tokens)]
    detected = classify_words(probe, detector)
    labels = [w["language"] for w in detected]
    fallback = "pt" if "portuguese" in fallback_language.lower() else "en"
    resolved = labels[:]
    for i, label in enumerate(labels):
        if label != "uncertain":
            continue
        left = next((labels[j] for j in range(i - 1, max(-1, i - 3), -1) if labels[j] != "uncertain"), None)
        right = next((labels[j] for j in range(i + 1, min(len(labels), i + 3)) if labels[j] != "uncertain"), None)
        if left and left == right:
            resolved[i] = left
        elif left and not right:
            resolved[i] = left
        elif right and not left:
            resolved[i] = right
        else:
            resolved[i] = fallback
    groups = []
    for token, lang in zip(tokens, resolved):
        align_language = "Portuguese" if lang == "pt" else "English"
        if not groups or groups[-1][0] != align_language:
            groups.append([align_language, [token]])
        else:
            groups[-1][1].append(token)
    return [(language, " ".join(group)) for language, group in groups]


def main():
    parser = argparse.ArgumentParser(description="Chunked transcription and language labeling for long recordings.")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--peak-normalize", action="store_true", help="Scale a copy to a 0.85 peak before processing.")
    parser.add_argument("--chunk-seconds", type=float, default=CHUNK_SECONDS)
    parser.add_argument("--overlap-seconds", type=float, default=OVERLAP_SECONDS)
    parser.add_argument("--split-language-align", action="store_true",
                        help="Classify transcript text first, then align Portuguese/English runs separately.")
    args = parser.parse_args()
    if args.chunk_seconds <= 0 or args.overlap_seconds < 0 or args.overlap_seconds * 2 >= args.chunk_seconds:
        parser.error("chunk seconds must be positive and overlap must be nonnegative and less than half a chunk")
    audio = args.audio if args.audio.is_absolute() else ROOT / args.audio
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if not audio.is_file():
        raise FileNotFoundError(f"Could not find audio file: {audio}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This test expects your NVIDIA GPU.")

    samples, sample_rate = sf.read(str(audio), dtype="float32", always_2d=True)
    duration = len(samples) / sample_rate
    peak_gain = 1.0
    if args.peak_normalize:
        peak = float(abs(samples).max())
        if peak > 0:
            peak_gain = 0.85 / peak
            samples = samples * peak_gain
    detector = LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.PORTUGUESE).build()
    print("GPU:", torch.cuda.get_device_name(0))
    print(f"Audio: {duration:.2f}s, {sample_rate} Hz, {samples.shape[1]} channel(s)")
    if args.peak_normalize:
        print(f"Peak-normalization gain: {peak_gain:.2f}x ({20.0 * __import__('math').log10(peak_gain):.1f} dB)")

    print("Loading Qwen3-ASR...")
    asr = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0",
        max_inference_batch_size=1, max_new_tokens=512,
    )
    print("Loading Qwen3 Forced Aligner...")
    aligner = Qwen3ForcedAligner.from_pretrained(
        "Qwen/Qwen3-ForcedAligner-0.6B", dtype=torch.bfloat16, device_map="cuda:0",
    )

    combined = []
    chunk_records = []
    core_start = 0.0
    with tempfile.TemporaryDirectory(prefix="peakcut-qwen-chunks-") as temp_dir:
        temp_dir = Path(temp_dir)
        chunk_index = 0
        while core_start < duration:
            core_end = min(duration, core_start + args.chunk_seconds)
            window_start = max(0.0, core_start - args.overlap_seconds)
            window_end = min(duration, core_end + args.overlap_seconds)
            a = int(window_start * sample_rate)
            b = int(window_end * sample_rate)
            chunk_path = temp_dir / f"chunk_{chunk_index:03d}.wav"
            sf.write(chunk_path, samples[a:b], sample_rate, subtype="PCM_16")
            print(f"\nChunk {chunk_index + 1}: {window_start:.2f}-{window_end:.2f}s")

            results = asr.transcribe(audio=str(chunk_path), language=None)
            if not results or not results[0].text.strip():
                chunk_records.append({"start": core_start, "end": core_end, "error": "No transcription returned"})
                core_start = core_end
                chunk_index += 1
                continue
            result = results[0]
            transcript = result.text.strip()
            language = getattr(result, "language", None) or "Portuguese"
            print(f"[{language}] {transcript}")
            groups = _language_groups(transcript, language, detector) if args.split_language_align else [(language, transcript)]
            chunk_aligned = 0
            chunk_kept = 0
            chunk_errors = []
            for align_language, group_text in groups:
                aligned = aligner.align(audio=str(chunk_path), text=group_text, language=align_language)
                if not aligned or not aligned[0]:
                    chunk_errors.append(f"No alignment for {align_language} text")
                    continue
                chunk_aligned += len(aligned[0])
                for item in aligned[0]:
                    start = float(item.start_time) + window_start
                    end = float(item.end_time) + window_start
                    midpoint = (start + end) / 2
                    if core_start <= midpoint < core_end:
                        combined.append(SimpleNamespace(
                            start_time=start,
                            end_time=end,
                            text=str(item.text).strip(),
                        ))
                        chunk_kept += 1
            chunk_records.append({"start": core_start, "end": core_end, "language": language,
                                  "transcript": transcript, "alignment_groups": groups,
                                  "aligned_words": chunk_aligned, "kept_words": chunk_kept, "errors": chunk_errors})
            print(f"Aligned {chunk_aligned} across {len(groups)} language run(s); retained {chunk_kept} core words")
            core_start = core_end
            chunk_index += 1

    combined.sort(key=lambda w: (w.start_time, w.end_time))
    words = classify_words(combined, detector)
    segments = group_segments(words)
    payload = {
        "audio_file": str(audio),
        "duration_seconds": round(duration, 3),
        "method": {"chunk_seconds": args.chunk_seconds, "overlap_seconds": args.overlap_seconds,
                   "peak_normalized": args.peak_normalize, "split_language_align": args.split_language_align},
        "chunks": chunk_records,
        "transcript": " ".join(c["transcript"] for c in chunk_records if c.get("transcript")),
        "segments": segments,
        "words": words,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    zero_duration = sum(w["end"] <= w["start"] for w in words)
    beyond_audio = sum(w["end"] > duration + 0.25 for w in words)
    print("\n=== CHUNKED LANGUAGE TIMELINE ===")
    for segment in segments:
        print(f"{segment['start']:6.2f}s - {segment['end']:6.2f}s [{segment['language'].upper():9}] {segment['text']}")
    print(f"\nWords: {len(words)}; zero-duration: {zero_duration}; beyond audio: {beyond_audio}")
    print("Saved:", output.resolve())


if __name__ == "__main__":
    main()
