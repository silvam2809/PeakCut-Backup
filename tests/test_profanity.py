import unicodedata
import unittest

from studio import profanity


class ProfanityFlagTests(unittest.TestCase):
    def test_requested_english_example_gets_a_timestamped_review_flag(self):
        example = "nig" + "ga"
        flags = profanity.find_flags([{"w": example, "s": 5.2, "e": 5.6}], 5.0, 6.0)
        self.assertTrue(any("en" in f["language_codes"] and f["start"] == 5.2 for f in flags))

    def test_mixed_english_and_portuguese_words_are_scanned_together(self):
        words = [
            {"w": "foda-se", "s": 1.0, "e": 1.5},
            {"w": "fuck", "s": 2.0, "e": 2.3},
        ]
        flags = profanity.find_flags(words, 0.0, 3.0)
        languages = {code for flag in flags for code in flag["language_codes"]}
        self.assertIn("pt", languages)
        self.assertIn("en", languages)

    def test_phrase_is_flagged_as_one_review_span(self):
        words = [
            {"w": "vai", "s": 1.0, "e": 1.1},
            {"w": "tomar", "s": 1.12, "e": 1.35},
            {"w": "no", "s": 1.4, "e": 1.48},
            {"w": "cu", "s": 1.5, "e": 1.7},
        ]
        flags = profanity.find_flags(words, 0.0, 2.0)
        self.assertTrue(any(f["text"].lower() == "vai tomar no cu" and "pt" in f["language_codes"] for f in flags))

    def test_matching_uses_word_boundaries(self):
        flags = profanity.find_flags([{"w": "assistant", "s": 0.0, "e": 0.6}], 0.0, 1.0)
        self.assertEqual(flags, [])

    def test_unspaced_cjk_text_can_match_a_chinese_list_entry(self):
        term = next(
            entry[0] for entry in profanity._LEXICONS["zh"]
            if len(entry) == 1 and len(entry[0]) >= 2 and any("CJK" in unicodedata.name(c, "") for c in entry[0])
        )
        flags = profanity.find_flags([{"w": "好" + term + "好", "s": 3.0, "e": 3.8}], 0.0, 5.0)
        self.assertTrue(any("zh" in f["language_codes"] for f in flags))


if __name__ == "__main__":
    unittest.main()
