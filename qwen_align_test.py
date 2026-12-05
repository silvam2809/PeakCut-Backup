import torch
from qwen_asr import Qwen3ForcedAligner

print("Loading Qwen3 Forced Aligner...")
print("GPU:", torch.cuda.get_device_name(0))

aligner = Qwen3ForcedAligner.from_pretrained(
    "Qwen/Qwen3-ForcedAligner-0.6B",
    dtype=torch.bfloat16,
    device_map="cuda:0",
)

transcript = (
    "tá bom tem que fazer cinco segundos em uma língua "
    "e cinco segundos em outro então like it's pretty easy "
    "to do that five seconds each I'm really not trying at all "
    "e você tem que tentar né tem que tentar ver se está dando "
    "certo se está detectando"
)

print("\nAligning transcript with mixed-test.wav...")

results = aligner.align(
    audio="mixed-test.wav",
    text=transcript,
    language="Portuguese",
)

print("\nWORD TIMESTAMPS:")
for item in results[0]:
    print(
        f"{item.start_time:7.3f}s - "
        f"{item.end_time:7.3f}s | {item.text}"
    )

print("\nAlignment complete!")
