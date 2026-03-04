# Module 04 Exercises

## Exercise 1: Adapter Target Modules

- Inspect your base model architecture.
- Adjust LoRA `target_modules` accordingly.
- Compare trainable parameter count and quality.

## Exercise 2: Prompt Template Robustness

- Create 3 instruction templates.
- Fine-tune with each template separately.
- Evaluate instruction-following consistency.

## Exercise 3: Preference Dataset Quality

- Add at least 30 high-quality chosen/rejected pairs.
- Track DPO loss and qualitative output differences.

## Exercise 4: Alignment Regression Audit

- Build a small refusal test set with harmful prompts.
- Compare behavior before and after SFT/DPO.

## Exercise 5: Safety-Utility Tradeoff

- Adjust DPO `beta` in `[0.05, 0.1, 0.2]`.
- Note impact on helpfulness vs strictness.

## Review Questions

1. Why use LoRA instead of full fine-tuning in many production settings?
2. Why do preference labels need strong quality control?
3. How can post-training improve capability but hurt safety?
