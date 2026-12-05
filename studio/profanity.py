"""Find possible offensive words and prepare review-only/censored clip outputs."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path


_WORDS_DIR = Path(__file__).with_name("profanity_lists")
_TOKEN = re.compile(r"[^\W_]+(?:[!$@]+[^\W_]+)*", re.UNICODE)
_RUNS = re.compile(r"(.)\1+", re.DOTALL)
_CJK_LANGS = {"zh", "ja", "ko", "th"}
_LEET = str.maketrans({"0": "o", "1": "i", "!": "i", "3": "e", "4": "a",
                       "5": "s", "$": "s", "7": "t", "8": "b", "9": "g", "@": "a"})


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return text


def _tokens(text: str) -> list[str]:
    return [m.group(0) for m in _TOKEN.finditer(_plain(text))]


def _variants(token: str) -> set[str]:
    token = _plain(token)
    out = {token} if token else set()
    if any(c.isdigit() or c in "!$@" for c in token):
        out.add(token.translate(_LEET))
    # Catch simple emphasis/elongation in ASR output while retaining the exact form.
    for form in tuple(out):
        out.add(_RUNS.sub(r"\1\1", form))
        out.add(_RUNS.sub(r"\1", form))
    return {v for v in out if v}


def _lexicons() -> dict[str, set[tuple[str, ...]]]:
    found: dict[str, set[tuple[str, ...]]] = {}
    if not _WORDS_DIR.is_dir():
        return found
    for path in sorted(_WORDS_DIR.glob("*.txt")):
        terms = set()
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            toks = _tokens(line.strip())
            if 1 <= len(toks) <= 8 and all(len(t) <= 40 for t in toks):
                terms.add(tuple(toks))
        if terms:
            found[path.stem.lower()] = terms
    return found


_LEXICONS = _lexicons()
_STARTS: dict[str, dict[str, list[tuple[str, ...]]]] = {}
_MAX_WORDS: dict[str, int] = {}
for _lang, _terms in _LEXICONS.items():
    by_first: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for _term in _terms:
        by_first[_term[0]].append(_term)
    _STARTS[_lang] = dict(by_first)
    _MAX_WORDS[_lang] = max(map(len, _terms), default=1)


def find_flags(words: list[dict], start: float, end: float) -> list[dict]:
    """Return possible lexicon matches in the absolute source-time interval.

    The detector scans all bundled languages so code-switches need no one-language
    setting. Returned times are absolute source seconds; clients can subtract clip
    start to show the offset inside the rendered clip. The original transcript is
    preserved verbatim.
    """
    if not _LEXICONS or not words:
        return []
    tokens: list[dict] = []
    ordered_words = sorted(enumerate(words), key=lambda x: float(x[1].get("s", 0) or 0))
    for source_index, item in ordered_words:
        try:
            ws, we = float(item.get("s")), float(item.get("e"))
        except (TypeError, ValueError):
            continue
        if we <= start or ws >= end or we <= ws:
            continue
        surface = str(item.get("w") or "")
        for token in _tokens(surface):
            tokens.append({"key": token, "surface": surface, "source_index": source_index, "s": ws, "e": we})
    if not tokens:
        return []

    # A lexicon entry must match complete transcript tokens, never a substring of
    # a harmless longer word. A phrase may span up to eight adjacent spoken words.
    merged: dict[tuple[int, int], set[str]] = defaultdict(set)
    for lang, by_first in _STARTS.items():
        for i, current in enumerate(tokens):
            for first in _variants(current["key"]):
                for term in by_first.get(first, ()):
                    j = i + len(term)
                    if j > len(tokens):
                        continue
                    actual = tokens[i:j]
                    if any(actual[k + 1]["s"] - actual[k]["e"] > 1.25 for k in range(len(actual) - 1)):
                        continue
                    if all(term[k] in _variants(actual[k]["key"]) for k in range(len(term))):
                        merged[(i, j)].add(lang)

    # Chinese, Japanese, Korean and Thai transcripts often arrive without spaces.
    # Their source lists are character strings, so allow a listed term inside one
    # ASR token and still flag its word timestamp for review.
    for lang in _CJK_LANGS.intersection(_LEXICONS):
        terms = {term[0] for term in _LEXICONS[lang] if len(term) == 1 and len(term[0]) >= 2}
        for i, current in enumerate(tokens):
            for form in _variants(current["key"]):
                for term in terms:
                    if term in form:
                        merged[(i, i + 1)].add(lang)

    spans = sorted(((i, j, langs) for (i, j), langs in merged.items()), key=lambda item: (item[0], -(item[1] - item[0])))
    compact = []
    for i, j, langs in spans:
        container = next((entry for entry in compact if entry[0] <= i and entry[1] >= j), None)
        if container:
            container[2].update(langs)
        else:
            compact.append([i, j, set(langs)])

    flags = []
    for i, j, langs in compact:
        first, last = tokens[i], tokens[j - 1]
        left, right = max(start, first["s"]), min(end, last["e"])
        if right <= left:
            continue
        surfaces = []
        previous_source = None
        for token in tokens[i:j]:
            if token["source_index"] != previous_source:
                surfaces.append(token["surface"])
                previous_source = token["source_index"]
        flags.append({
            "type": "possible_offensive_language",
            "text": " ".join(surfaces),
            "start": round(left, 2),
            "end": round(right, 2),
            "language_codes": sorted(langs),
            "source": "multilingual_word_list",
        })
    return flags


def censor_words(words: list[dict], flags: list[dict], padding: float = 0.08) -> list[dict]:
    """Replace flagged caption spans with one placeholder, without changing stored words.

    The short padding helps cover timing drift between word alignment and audio.
    Callers should pass clip-relative timestamps for both arguments.
    """
    spans = []
    for flag in flags or []:
        try:
            a, b = float(flag["start"]) - padding, float(flag["end"]) + padding
        except (KeyError, TypeError, ValueError):
            continue
        if b > a:
            spans.append((max(0.0, a), b))
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    if not merged:
        return [dict(word) for word in words]

    out = []
    inserted = set()
    for word in words:
        try:
            ws, we = float(word.get("s")), float(word.get("e"))
        except (TypeError, ValueError):
            out.append(dict(word))
            continue
        hit = next((i for i, (a, b) in enumerate(merged) if ws < b and we > a), None)
        if hit is None:
            out.append(dict(word))
        elif hit not in inserted:
            a, b = merged[hit]
            out.append({"w": "[CENSORED]", "s": max(0.0, a), "e": b})
            inserted.add(hit)
    # A match can be flagged even if the recognizer produced no matching caption word.
    for i, (a, b) in enumerate(merged):
        if i not in inserted:
            out.append({"w": "[CENSORED]", "s": a, "e": b})
    return sorted(out, key=lambda word: float(word.get("s", 0) or 0))
