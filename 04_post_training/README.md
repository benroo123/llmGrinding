# Module 04: Post-Training and Alignment

## Outcomes

You should be able to:

- Explain instruction tuning (SFT) and preference tuning goals
- Fine-tune an open model using LoRA adapters
- Understand DPO objective at implementation level
- Design alignment evaluation for helpfulness/safety tradeoffs

## Post-Training Stages

1. **SFT (Supervised Fine-Tuning)**
- Train on instruction-response pairs
- Improve task following and style control

2. **Preference Optimization (DPO/RLHF Family)**
- Use chosen vs rejected response pairs
- Learn preference signal without reward model deployment complexity

3. **Safety and Policy**
- Refusal calibration
- Harmful request handling
- Prompt injection resistance in tool contexts

## Files

- `code/sft_lora.py`: LoRA-based SFT template
- `code/dpo_trainer.py`: minimal DPO training loop
- `exercises.md`: alignment experiments and audits

## Run (requires GPU for practical speed)

```bash
python3 04_post_training/code/sft_lora.py --base_model distilgpt2 --output_dir ./checkpoints/sft_lora
python3 04_post_training/code/dpo_trainer.py --base_model distilgpt2 --output_dir ./checkpoints/dpo
```

## Production Notes

- Track regression on refusal behavior after SFT.
- Keep separate eval sets for capability and safety.
- Store adapter versions with exact data snapshot hashes.
