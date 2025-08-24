python -m vllm.entrypoints.openai.api_server \
--model /root/autodl-tmp/KG+RAG+LLM/output/Qwen2.5-7B-Instruct/v1-20250301-161935/checkpoint-1400-merged \
--dtype auto \
--api-key token-abc123 \
--gpu-memory-utilization 0.95
