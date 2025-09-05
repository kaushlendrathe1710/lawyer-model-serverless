#!/bin/bash
set -e
echo "[startup] Pre-downloading model + tokenizer..."

python - <<PY
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

base = os.getenv("MODEL_ID")
lora = os.getenv("LORA_ID")
token = os.getenv("HF_TOKEN")

print(f"Preloading base: {base}")
tok = AutoTokenizer.from_pretrained(lora, trust_remote_code=True, token=token)
model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, token=token)
_ = PeftModel.from_pretrained(model, lora, token=token)
print("Preload done.")
PY
