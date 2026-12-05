"""Focused regression checks for qwen_pipeline_test.py's local language classifier."""
from types import SimpleNamespace

from lingua import Language, LanguageDetectorBuilder

from qwen_pipeline_test import classify_words, group_segments


def aligned(text, start, end):
    return SimpleNamespace(text=text, start_time=start, end_time=end)


def main():
    detector = LanguageDetectorBuilder.from_languages(
        Language.ENGLISH, Language.PORTUGUESE
    ).build()
    pt_before = "tá bom tem que fazer cinco segundos em uma língua e cinco segundos em outro então".split()
    english = "like it's pretty easy to do that five seconds each I'm really not trying at all".split()
    pt_after = "e você tem que tentar né".split()
    sample = []
    start = 0.0
    for text in pt_before + english:
        sample.append(aligned(text, start, start + 0.16))
        start += 0.20
    # The pause separates the English phrase from a Portuguese switch word.
    start += 0.64
    for text in pt_after:
        sample.append(aligned(text, start, start + 0.16))
        start += 0.20
    words = classify_words(sample, detector)
    labels = [word["language"] for word in words]
    expected = ["pt"] * len(pt_before) + ["uncertain"] + ["en"] * (len(english) - 1) + ["pt"] * len(pt_after)
    assert labels == expected, list(zip([w.text for w in sample], labels))

    segments = group_segments(words)
    assert [segment["language"] for segment in segments] == [
        "pt", "uncertain", "en", "pt"
    ]
    print("Portuguese/English boundary regression checks: PASS")


if __name__ == "__main__":
    main()
