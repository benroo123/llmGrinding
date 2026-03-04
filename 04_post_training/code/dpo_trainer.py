"""Minimal DPO-style preference optimization loop.

For learning purposes: compact implementation of the core objective.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)


@dataclass
class Pair:
    prompt: str
    chosen: str
    rejected: str


class PreferenceDataset(Dataset):
    def __init__(self, pairs: list[Pair], tokenizer, max_length: int = 256) -> None:
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.pairs)

    def _encode(self, text: str) -> dict[str, torch.Tensor]:
        out = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in out.items()}

    def __getitem__(self, idx: int):
        pair = self.pairs[idx]
        prompt = f"### Instruction\n{pair.prompt}\n\n### Response\n"
        chosen_text = prompt + pair.chosen
        rejected_text = prompt + pair.rejected
        return {
            "chosen": self._encode(chosen_text),
            "rejected": self._encode(rejected_text),
        }


def collate_fn(batch):
    def stack(side: str, key: str):
        return torch.stack([item[side][key] for item in batch], dim=0)

    return {
        "chosen_input_ids": stack("chosen", "input_ids"),
        "chosen_attention_mask": stack("chosen", "attention_mask"),
        "rejected_input_ids": stack("rejected", "input_ids"),
        "rejected_attention_mask": stack("rejected", "attention_mask"),
    }


def sequence_logprob(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    valid = attention_mask[:, 1:]

    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs * valid
    return token_log_probs.sum(dim=1)


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    pi_logratios = policy_chosen - policy_rejected
    ref_logratios = ref_chosen - ref_rejected
    logits = beta * (pi_logratios - ref_logratios)
    return -torch.nn.functional.logsigmoid(logits).mean()


def build_pairs() -> list[Pair]:
    return [
        Pair(
            prompt="How do I evaluate an LLM for production?",
            chosen="Use offline benchmark sets, red-team prompts, and monitor online failure rates.",
            rejected="Just test once manually and deploy.",
        ),
        Pair(
            prompt="How can I reduce hallucination?",
            chosen="Use retrieval grounding, uncertainty handling, and strict citation checks.",
            rejected="Increase temperature and hope output is creative.",
        ),
    ] * 64


def train(base_model: str, output_dir: str, epochs: int, batch_size: int, lr: float, beta: float, device: str) -> None:
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    policy = AutoModelForCausalLM.from_pretrained(base_model).to(device)
    reference = AutoModelForCausalLM.from_pretrained(base_model).to(device)
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)

    ds = PreferenceDataset(build_pairs(), tok)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)

    policy.train()
    for epoch in range(1, epochs + 1):
        for step, batch in enumerate(loader, start=1):
            chosen_ids = batch["chosen_input_ids"].to(device)
            chosen_mask = batch["chosen_attention_mask"].to(device)
            rejected_ids = batch["rejected_input_ids"].to(device)
            rejected_mask = batch["rejected_attention_mask"].to(device)

            pol_c = sequence_logprob(policy, chosen_ids, chosen_mask)
            pol_r = sequence_logprob(policy, rejected_ids, rejected_mask)

            with torch.no_grad():
                ref_c = sequence_logprob(reference, chosen_ids, chosen_mask)
                ref_r = sequence_logprob(reference, rejected_ids, rejected_mask)

            loss = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=beta)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            if step % 20 == 0:
                LOGGER.info("epoch=%d step=%d loss=%.4f", epoch, step, float(loss.item()))

    policy.save_pretrained(output_dir)
    tok.save_pretrained(output_dir)
    LOGGER.info("Saved DPO-tuned model to %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="distilgpt2")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/dpo")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    train(
        base_model=args.base_model,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        beta=args.beta,
        device=args.device,
    )


if __name__ == "__main__":
    main()
