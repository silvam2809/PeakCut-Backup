import torch
from qwen_asr import Qwen3ASRModel

print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("\nLoading Qwen3-ASR 1.7B...")

model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-1.7B",
    dtype=torch.bfloat16,
    device_map="cuda:0",
    max_inference_batch_size=1,
    max_new_tokens=512,
)

print("\nModel loaded! Testing mixed recording...\n")

results = model.transcribe(
    audio="mixed-test.wav",
    language=None,
)

for result in results:
    print("DETECTED LANGUAGE:", result.language)
    print("TRANSCRIPTION:", result.text)

print("\nGPU memory used:",
      round(torch.cuda.memory_allocated(0) / 1024**3, 2), "GB")
