"""LoRA-based supervised fine-tuning template.

This is a compact but production-structured example.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)


@dataclass
class Example:
    instruction: str
    response: str


def build_dataset() -> Dataset:
    examples = [
        Example("Explain attention in one paragraph.", "Attention computes token relevance scores and mixes contextual information."),
        Example("What is perplexity?", "Perplexity is the exponentiated average negative log-likelihood for language modeling."),
        Example("How to reduce hallucinations?", "Use retrieval augmentation, constrained decoding, and targeted evaluation."),
    ]

    rows = [{"text": f"### Instruction\n{e.instruction}\n\n### Response\n{e.response}"} for e in examples]
    return Dataset.from_list(rows)


def tokenize_dataset(dataset: Dataset, tokenizer, max_length: int) -> Dataset:
    def _tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    return dataset.map(_tokenize, batched=True, remove_columns=["text"])


def train(base_model: str, output_dir: str, max_steps: int, lr: float, batch_size: int) -> None:
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["c_attn", "c_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    dataset = tokenize_dataset(build_dataset(), tokenizer, max_length=256)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        max_steps=max_steps,
        logging_steps=10,
        save_steps=max(50, max_steps // 2),
        bf16=torch.cuda.is_available(),
        fp16=False,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    LOGGER.info("Saved LoRA adapter and tokenizer to %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="distilgpt2")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/sft_lora")
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    train(
        base_model=args.base_model,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        lr=args.lr,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
