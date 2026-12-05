import argparse
import json
from pathlib import Path

import torch
from lingua import Language, LanguageDetectorBuilder
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner


ROOT = Path(__file__).resolve().parent
MIN_CONFIDENCE = 0.75
MIN_MARGIN = 0.25
CONTEXT_WORDS = 2
PAUSE_BOUNDARY_SECONDS = 0.45


def _score(detector, context):
    return {
        str(value.language).replace("Language.", "").lower(): float(value.value)
        for value in detector.compute_language_confidence_values(context)
    }


def _strong_language(scores):
    pt = scores.get("portuguese", 0.0)
    en = scores.get("english", 0.0)
    best, other = ("pt", en) if pt >= en else ("en", pt)
    confidence = max(pt, en)
    return best if confidence >= MIN_CONFIDENCE and confidence - other >= MIN_MARGIN else None


def classify_words(aligned, detector):
    """Label words only when the nearby evidence supports the same language."""
    texts = [str(item.text).strip() for item in aligned]
    timings = [
        {"start": float(item.start_time), "end": float(item.end_time)}
        for item in aligned
    ]
    words = []

    for i, item in enumerate(aligned):
        left_indices = []
        for j in range(i - 1, max(-1, i - CONTEXT_WORDS - 1), -1):
            if timings[j + 1]["start"] - timings[j]["end"] > PAUSE_BOUNDARY_SECONDS:
                break
            left_indices.append(j)
        left_indices.reverse()

        right_indices = []
        for j in range(i + 1, min(len(aligned), i + CONTEXT_WORDS + 1)):
            if timings[j]["start"] - timings[j - 1]["end"] > PAUSE_BOUNDARY_SECONDS:
                break
            right_indices.append(j)

        text = texts[i]
        left_context = " ".join([texts[j] for j in left_indices] + [text]).strip()
        right_context = " ".join([text] + [texts[j] for j in right_indices]).strip()
        context = " ".join(
            [texts[j] for j in left_indices] + [text] + [texts[j] for j in right_indices]
        ).strip()

        side_scores = []
        side_labels = []
        for side_context in (left_context, right_context):
            # A single word carries too little evidence by itself.
            if len(side_context.split()) < 2:
                continue
            scores = _score(detector, side_context)
            side_scores.append(scores)
            side_labels.append(_strong_language(scores))

        strong = [label for label in side_labels if label is not None]
        if len(strong) == 2 and strong[0] != strong[1]:
            label = "uncertain"
        elif strong:
            label = strong[0]
        else:
            label = "uncertain"

        if side_scores:
            pt = sum(s.get("portuguese", 0.0) for s in side_scores) / len(side_scores)
            en = sum(s.get("english", 0.0) for s in side_scores) / len(side_scores)
        else:
            pt = en = 0.0

        words.append({
            "start": round(timings[i]["start"], 3),
            "end": round(timings[i]["end"], 3),
            "text": text,
            "language": label,
            "pt_confidence": round(pt, 4),
            "en_confidence": round(en, 4),
            "context": context,
            "left_context": left_context,
            "right_context": right_context,
        })

    return words


def group_segments(words):
    segments = []
    for word in words:
        if (
            not segments
            or segments[-1]["language"] != word["language"]
            or word["start"] - segments[-1]["end"] > 0.8
        ):
            segments.append({
                "start": word["start"],
                "end": word["end"],
                "language": word["language"],
                "text": word["text"],
            })
        else:
            segments[-1]["end"] = word["end"]
            segments[-1]["text"] += " " + word["text"]
    return segments


def main():
    parser = argparse.ArgumentParser(description="Transcribe and label a Portuguese/English recording.")
    parser.add_argument("--audio", type=Path, default=ROOT / "mixed-test.wav")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "mixed-test_segments_candidate.json",
        help="Output JSON path (defaults to a new file so the original result is preserved).",
    )
    args = parser.parse_args()
    audio = args.audio if args.audio.is_absolute() else ROOT / args.audio
    output = args.output if args.output.is_absolute() else ROOT / args.output

    if not audio.is_file():
        raise FileNotFoundError(f"Could not find audio file: {audio}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This test expects your NVIDIA GPU.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("\n1/3 Loading Qwen3-ASR...")
    asr = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=1,
        max_new_tokens=512,
    )

    print("\n2/3 Transcribing...")
    results = asr.transcribe(audio=str(audio), language=None)
    if not results:
        raise RuntimeError("Qwen returned no transcription.")
    transcript_result = results[0]
    transcript = transcript_result.text.strip()
    detected_language = getattr(transcript_result, "language", None) or "Portuguese"
    print("Qwen overall language:", detected_language)
    print("Transcript:", transcript)

    print("\n3/3 Loading Qwen3 Forced Aligner...")
    aligner = Qwen3ForcedAligner.from_pretrained(
        "Qwen/Qwen3-ForcedAligner-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    print("Aligning words...")
    aligned_batches = aligner.align(
        audio=str(audio),
        text=transcript,
        language=detected_language,
    )
    if not aligned_batches or not aligned_batches[0]:
        raise RuntimeError("The aligner returned no word timestamps.")

    detector = LanguageDetectorBuilder.from_languages(
        Language.ENGLISH, Language.PORTUGUESE
    ).build()
    words = classify_words(aligned_batches[0], detector)
    segments = group_segments(words)
    data = {
        "audio_file": str(audio),
        "qwen_language_label": detected_language,
        "transcript": transcript,
        "segments": segments,
        "words": words,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== LANGUAGE TIMELINE ===")
    for segment in segments:
        print(
            f'{segment["start"]:6.2f}s - {segment["end"]:6.2f}s '
            f'[{segment["language"].upper():9}] {segment["text"]}'
        )
    print(f"\nDetailed results saved to: {output.resolve()}")
    print("Check uncertain words and boundaries; this is an experimental local classifier.")


if __name__ == "__main__":
    main()
