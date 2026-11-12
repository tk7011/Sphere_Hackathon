#!/usr/bin/env bash
# Model server for the pipeline on one RTX PRO 6000 (Brev). Run: VLLM_API_KEY=... bash scripts/serve_vllm.sh 2>&1 | tee ~/vllm.log
# FP8 weights + MTP drafting for speed; the served name stays Qwen/Qwen3.8-27B so OPENAI_MODEL does not change.
# No --kv-cache-dtype fp8: with MTP it needs a FlashInfer JIT build (ninja) that this machine lacks.
# If it fails to start, drop --speculative-config first. The key comes from the env and is never committed.
set -euo pipefail
VLLM=${VLLM:-$(command -v vllm || echo /home/ubuntu/vllm/.venv/bin/vllm)}
export PATH="$(dirname "$VLLM"):$PATH"  # vLLM's own tools next to it
exec "$VLLM" serve Qwen/Qwen3.8-27B-FP8 --served-model-name Qwen/Qwen3.8-27B --port 8000 \
  --max-model-len 65536 --limit-mm-per-prompt '{"image": 9}' --reasoning-parser qwen3 \
  --max-num-seqs 16 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --api-key "${VLLM_API_KEY:?set VLLM_API_KEY to the key the pipeline sends as OPENAI_API_KEY}" "$@"
