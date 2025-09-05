import os
import torch
import runpod
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ---------- Config from environment (set these in RunPod endpoint) ----------
BASE_MODEL = os.getenv("MODEL_ID", "meta-llama/Meta-Llama-3.1-8B")
LORA_REPO  = os.getenv("LORA_ID",  "shristi0777/llama-finetuned2")
HF_TOKEN   = os.getenv("HF_TOKEN")  # required for gated/private repos

# ---------- Globals (cached across requests on warm workers) ----------
model = None
tokenizer = None

def load_model():
    """Called once on cold start to load tokenizer + model into memory."""
    global model, tokenizer

    print(f"[init] Loading tokenizer from LoRA repo: {LORA_REPO}")
    tokenizer = AutoTokenizer.from_pretrained(
        LORA_REPO, 
        trust_remote_code=True, 
        token=HF_TOKEN
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"[init] Loading base model with 4-bit quantization: {BASE_MODEL}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        token=HF_TOKEN,
        low_cpu_mem_usage=True
        # Optionally: attn_implementation="flash_attention_2",
    )

    print(f"[init] Attaching LoRA adapter: {LORA_REPO}")
    lora_model = PeftModel.from_pretrained(
        base_model, 
        LORA_REPO,
        token=HF_TOKEN
    )
    lora_model.eval()

    # Small inference speedups
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)

    print("[init] Model loaded successfully.")
    model = lora_model
    return "Ready"

def handler(job):
    """RunPod calls this per request."""
    global model, tokenizer
    if model is None or tokenizer is None:
        load_model()

    payload = job.get("input", {}) or {}
    prompt = payload.get("prompt", "")
    max_new_tokens = int(payload.get("max_new_tokens", 200))
    temperature = float(payload.get("temperature", 0.7))
    do_sample = bool(payload.get("do_sample", True))

    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=tokenizer.eos_token_id
            )

        text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Remove echoed prompt if present
        if text.startswith(prompt):
            text = text[len(prompt):].strip()

        return {"output": text}

    except Exception as e:
        return {"error": str(e)}

# Recommended: load once at cold start, then serve
runpod.serverless.start({"handler": handler, "init": load_model})
