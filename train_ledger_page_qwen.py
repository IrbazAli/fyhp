"""
train_ledger_page_qwen.py
=============================================================================
Aasaan Khata - Dedicated Full/Half-Page Ledger JSON QLoRA Trainer
Trains ./ledger_page_adapter directly on Base Qwen2.5-VL-7B-Instruct (isolated
from PUCIT prose / word crops) using HITL-verified ledger pages built by
build_ledger_page_dataset.py.

Usage:
  ./venv/bin/python build_ledger_page_dataset.py
  ./venv/bin/python train_ledger_page_qwen.py --epochs 6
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
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info


class LedgerPageJSONDataset(Dataset):
    """Dataset of full/half-page deskewed ledger images paired with structured JSON targets."""

    def __init__(self, json_path: str, processor, max_pixels: int = 1284505, min_pixels: int = 3136):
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
        assistant_json = conversations[1]["content"]

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image, "max_pixels": self.max_pixels, "min_pixels": self.min_pixels},
                    {"type": "text", "text": user_prompt},
                ],
            },
            {"role": "assistant", "content": assistant_json},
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


def main():
    parser = argparse.ArgumentParser(description="Train dedicated Full-Page Ledger JSON LoRA adapter.")
    parser.add_argument("--model_path", default="./qwen2.5-vl-7b")
    parser.add_argument("--train_json", default="./dataset/train_ledger_pages.json")
    parser.add_argument("--output_dir", default="./ledger_page_adapter")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_pixels", type=int, default=1284505)
    args = parser.parse_args()

    if not os.path.exists(args.train_json):
        raise FileNotFoundError(
            f"{args.train_json} not found. Run `./venv/bin/python build_ledger_page_dataset.py` first."
        )
    with open(args.train_json, "r", encoding="utf-8") as f:
        rows = json.load(f)
    if len(rows) < 5:
        raise ValueError(
            f"Found only {len(rows)} verified page(s) in {args.train_json}. "
            "Collect at least 15-30 HITL-verified ledger pages via 'Save HITL Corrections' before training."
        )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    dataset = LedgerPageJSONDataset(args.train_json, processor, max_pixels=args.max_pixels)
    collator = LedgerDataCollator(processor.tokenizer.pad_token_id)

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=2,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(model=model, args=train_args, train_dataset=dataset, data_collator=collator)
    trainer.train()
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"[LedgerPageTrainer] Saved dedicated full-page LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
