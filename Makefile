.PHONY: fmt lint test demo-foundations demo-transformer demo-pretrain demo-benchmark

fmt:
	python3 -m compileall .

lint:
	python3 -m py_compile 01_foundations/code/*.py 02_transformer/code/*.py 03_pretraining/code/*.py 04_post_training/code/*.py 05_inference/code/*.py 06_app/rag/*.py 06_app/agent/*.py

test:
	python3 -m unittest discover -s tests -p 'test_*.py'

demo-foundations:
	python3 01_foundations/code/mlp_from_scratch.py

demo-transformer:
	python3 02_transformer/code/train_tiny_gpt.py --max_steps 200

demo-pretrain:
	python3 03_pretraining/code/train_causal_lm.py --max_steps 200

demo-benchmark:
	python3 05_inference/code/benchmark_inference.py
