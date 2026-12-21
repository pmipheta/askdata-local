from huggingface_hub import snapshot_download

print(snapshot_download('Qwen/Qwen2.5-3B-Instruct', cache_dir='artifacts/hf_cache_distill'))
