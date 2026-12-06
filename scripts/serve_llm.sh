#!/bin/sh
# Serve the pinned press-release reader on this Mac (Apple silicon, MLX), restarting it if
# it dies. 16 GB machines: keep one small prompt cache and one request at a time.
#   sh scripts/serve_llm.sh            (then: newsalpha read-llm --config configs/wrds_earnings.yaml)
PY=${MLX_PYTHON:-.venv-mlx/bin/python}
while true; do
  "$PY" -m mlx_lm.server --model mlx-community/Qwen1.5-7B-Chat-4bit --port 8089 --host 127.0.0.1 \
    --prompt-cache-size 1 --prompt-cache-bytes 1500000000 --decode-concurrency 1 --prompt-concurrency 1
  echo "mlx_lm.server exited ($?); restarting in 10 s" >&2
  sleep 10
done
