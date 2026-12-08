"""
train_ledger_page_qwen.py
=============================================================================
Aasaan Khata — Full/Half-Page Ledger CoT + Vision+Merger+LLM LoRA Trainer

Trains ./ledger_page_adapter on Base Qwen2.5-VL-7B-Instruct (isolated from
PUCIT prose / single-word crops) using HITL-verified CoT + Hard-Negative
pages built by build_ledger_page_dataset.py:
  - Adapts LLM (layers 0..27) + Top ViT Blocks (20..31) + Vision-Language Merger
  - Supports r=32, alpha=64 LoRA at up to 2.0 MP resolution on RTX 4000 Ada (20 GB)
  - Supports 2-Stage Curriculum: Stage 1 (Real + Hard-Negatives) -> Stage 2 (Real Polish)
  - Writes ledger_cot_config.json so server.py auto-enables <think> decoding

Usage:
  ./venv/bin/python build_ledger_page_dataset.py
  ./venv/bin/python train_ledger_page_qwen.py --two_stage
=============================================================================
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch_patch
import json
import argparse

import torch
from torch.utils.data import Dataset
from PIL import Image, ImageOps

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info


LLM_ONLY_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
VISION_MERGER_LLM_REGEX = (
    r"(?:.*model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
    r"|.*visual\.blocks\.(?:2[0-9]|3[01])\.(?:attn\.(?:qkv|proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
    r"|.*visual\.merger\.mlp\.[02])$"
)


class LedgerPageJSONDataset(Dataset):
    """Dataset of deskewed/hard-negative ledger pages paired with <think> + JSON targets."""

    def __init__(self, json_path: str, processor, max_pixels: int = 2000000, min_pixels: int = 3136):
        self.processor = processor
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image_path = item["image"]
        conversations = item["conversations"]
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Training image not found: {image_path}")

        with Image.open(image_path) as raw_img:
            transposed = ImageOps.exif_transpose(raw_img)
            image = (transposed if transposed is not None else raw_img).convert("RGB")

        user_prompt = conversations[0]["content"].replace("<image>\n", "").strip()
        assistant_target = conversations[1]["content"]

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image, "max_pixels": self.max_pixels, "min_pixels": self.min_pixels},
                    {"type": "text", "text": user_prompt},
                ],
            },
            {"role": "assistant", "content": assistant_target},
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=False,
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"][0]
        labels = input_ids.clone()
        assistant_ids = self.processor.tokenizer("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        n_marker = len(assistant_ids)
        prompt_end = 0
        for i in range(len(input_ids) - n_marker):
            if input_ids[i:i + n_marker].tolist() == assistant_ids:
                prompt_end = i + n_marker
                break
        if prompt_end > 0:
            labels[:prompt_end] = -100

        out = {
            "input_ids": input_ids,
            "attention_mask": inputs["attention_mask"][0],
            "labels": labels,
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"],
        }
        if "mm_token_type_ids" in inputs:
            out["mm_token_type_ids"] = inputs["mm_token_type_ids"][0]
        return out


class LedgerDataCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        max_len = max(f["input_ids"].shape[0] for f in features)
        input_ids, attention_mask, labels, mm_types = [], [], [], []
        has_mm = all("mm_token_type_ids" in f for f in features)

        for f in features:
            pad_len = max_len - f["input_ids"].shape[0]
            input_ids.append(torch.cat([f["input_ids"], torch.full((pad_len,), self.pad_token_id, dtype=torch.long)]))
            attention_mask.append(torch.cat([f["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
            labels.append(torch.cat([f["labels"], torch.full((pad_len,), -100, dtype=torch.long)]))
            if has_mm:
                mm_types.append(torch.cat([f["mm_token_type_ids"], torch.zeros(pad_len, dtype=f["mm_token_type_ids"].dtype)]))

        batch = {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
            "pixel_values": torch.cat([f["pixel_values"] for f in features], dim=0),
            "image_grid_thw": torch.cat([f["image_grid_thw"] for f in features], dim=0),
        }
        if has_mm:
            batch["mm_token_type_ids"] = torch.stack(mm_types)
        return batch


def _detect_cot_in_dataset(rows: list) -> bool:
    for r in rows[:10]:
        convs = r.get("conversations") or []
        if len(convs) >= 2 and "<think>" in str(convs[1].get("content", "")):
            return True
    return False


def _run_stage(model, processor, json_path: str, out_dir: str, epochs: int, lr: float, max_pixels: int, max_steps: int = -1):
    dataset = LedgerPageJSONDataset(json_path, processor, max_pixels=max_pixels)
    collator = LedgerDataCollator(processor.tokenizer.pad_token_id)
    train_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=lr,
        warmup_steps=3,
        lr_scheduler_type="cosine",
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_strategy="epoch" if max_steps < 0 else "no",
        save_total_limit=2,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = Trainer(model=model, args=train_args, train_dataset=dataset, data_collator=collator)
    trainer.train()


def main():
    parser = argparse.ArgumentParser(description="Train dedicated Full-Page Ledger CoT + Vision/Merger/LLM LoRA adapter.")
    parser.add_argument("--model_path", default="./qwen2.5-vl-7b")
    parser.add_argument("--train_json", default="./dataset/train_ledger_pages.json")
    parser.add_argument("--real_json", default="./dataset/train_ledger_pages_real.json")
    parser.add_argument("--output_dir", default="./ledger_page_adapter")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--polish_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--polish_lr", type=float, default=3e-5)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=64)
    parser.add_argument("--max_pixels", type=int, default=2000000)
    parser.add_argument("--quant", type=int, choices=[4, 8], default=4)
    parser.add_argument("--llm_only", action="store_true", help="Disable ViT + Merger LoRA and train LLM only.")
    parser.add_argument("--two_stage", action="store_true", help="Stage 1 (augmented+real) then Stage 2 (real-only polish).")
    parser.add_argument("--min_real_pages", type=int, default=5)
    parser.add_argument("--dry_run", action="store_true", help="Run 1 step memory/gradient check without saving adapter.")
    args = parser.parse_args()

    if not os.path.exists(args.train_json):
        raise FileNotFoundError(
            f"{args.train_json} not found. Run `./venv/bin/python build_ledger_page_dataset.py` first."
        )
    with open(args.train_json, "r", encoding="utf-8") as f:
        rows = json.load(f)

    real_rows = rows
    if os.path.exists(args.real_json):
        with open(args.real_json, "r", encoding="utf-8") as f:
            real_rows = json.load(f)

    unique_real = len({r.get("sha256") or r.get("image") for r in real_rows})
    if not args.dry_run and unique_real < args.min_real_pages:
        raise ValueError(
            f"Found only {unique_real} unique verified page(s). "
            f"Collect at least {args.min_real_pages} (recommended 20-30) HITL-verified ledger pages before training."
        )

    use_think = _detect_cot_in_dataset(rows)
    if args.quant == 8:
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
    else:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        quantization_config=bnb_config,
        attn_implementation="sdpa",
        device_map={"": 0} if torch.cuda.is_available() else "auto",
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.enable_input_require_grads()

    targets = LLM_ONLY_MODULES if args.llm_only else VISION_MERGER_LLM_REGEX
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    if args.dry_run:
        _run_stage(
            model, processor, args.train_json, "/tmp/ledger_dry_run",
            epochs=1, lr=args.lr, max_pixels=args.max_pixels, max_steps=1,
        )
        print("[LedgerPageTrainer] Dry-run 1-step forward/backward succeeded cleanly.")
        return

    _run_stage(model, processor, args.train_json, args.output_dir, epochs=args.epochs, lr=args.lr, max_pixels=args.max_pixels)

    if args.two_stage and os.path.exists(args.real_json) and len(real_rows) >= 1:
        print("[LedgerPageTrainer] Starting Stage 2 real-only polishing pass...")
        _run_stage(
            model, processor, args.real_json, args.output_dir,
            epochs=args.polish_epochs, lr=args.polish_lr, max_pixels=args.max_pixels,
        )

    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "ledger_cot_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "use_think": use_think,
                "rank": args.rank,
                "alpha": args.alpha,
                "train_vision": not args.llm_only,
                "quant": args.quant,
                "max_pixels": args.max_pixels,
                "unique_real_pages": unique_real,
            },
            f,
            indent=2,
        )
    print(f"[LedgerPageTrainer] Saved dedicated full-page CoT+Vision LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
