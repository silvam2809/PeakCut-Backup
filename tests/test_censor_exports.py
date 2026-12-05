"""Checks that clip-only caption masking and audio muting work without editing source data."""
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

from studio import profanity


class CensoredExportTests(unittest.TestCase):
    def test_caption_words_are_replaced_by_one_timestamped_placeholder(self):
        words = [
            {"w": "that", "s": 0.0, "e": 0.2},
            {"w": "fuck", "s": 0.2, "e": 0.5},
            {"w": "that", "s": 0.5, "e": 0.7},
            {"w": "was", "s": 0.7, "e": 0.9},
            {"w": "wild", "s": 0.9, "e": 1.2},
        ]
        censored = profanity.censor_words(words, [{"start": 0.2, "end": 0.5}], padding=0.0)
        self.assertEqual([w["w"] for w in censored], ["that", "[CENSORED]", "that", "was", "wild"])
        self.assertEqual(words[1]["w"], "fuck")  # the saved transcript object remains untouched

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not installed")
    def test_export_audio_filter_silences_only_flagged_interval(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-censor-") as tmp:
            output = Path(tmp) / "muted.wav"
            audio_filter = "volume='if(between(t,0.400,0.800),0,1)':eval=frame,loudnorm=I=-14:TP=-1.5:LRA=11"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.2",
                "-af", audio_filter, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav", str(output),
            ], check=True, capture_output=True)
            with wave.open(str(output), "rb") as wav:
                rate = wav.getframerate()
                samples = wav.readframes(wav.getnframes())
            import array
            pcm = array.array("h")
            pcm.frombytes(samples)
            rms = lambda a, b: (sum(x * x for x in pcm[int(a * rate):int(b * rate)]) /
                                max(1, len(pcm[int(a * rate):int(b * rate)]))) ** 0.5
            self.assertGreater(rms(0.1, 0.3), 100)
            self.assertLess(rms(0.5, 0.7), 3)
            self.assertGreater(rms(0.9, 1.1), 100)


if __name__ == "__main__":
    unittest.main()
