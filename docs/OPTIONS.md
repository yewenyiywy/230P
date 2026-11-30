# Optional pieces

Everything here is off by default. None of it is needed to run the three studies in the
README.

## Signal-quality filters and distillation

| ID | What | Runs where | How to turn it on |
|---|---|---|---|
| T1 | FinBERT tone | CPU or GPU | `extraction.method: finbert`, or add to `signals.compare` |
| T4 | Cross-model disagreement | wherever the compared models run | list methods under `signals.compare` |
| T4 | Token-probability confidence | any endpoint with `logprobs` (vLLM) | `method: probe` with `model` and `base_url` |
| T5 | Novelty vs. the firm's prior 90 days | CPU (hashing, MiniLM) or GPU endpoint | `signals.novelty: true` |
| T5 | RAG prompt: prior news shown to the LLM | GPU (vLLM) | `extraction.rag: true` |
| T6 | Distilled student | GPU for training | see below |

Distillation on the GPU server:

```bash
newsalpha distill-data --config configs/alpaca_llm.yaml      # teacher labels, training period only
python -m newsalpha.distill.train_lora --base <student base model> \
    --data /data/230P/distill --out adapters/student_v1
vllm serve <student base model> --enable-lora --lora-modules student=adapters/student_v1
# set extraction.model: student, then:
newsalpha distill-eval --config configs/alpaca_llm.yaml      # field agreement on the val split
```

## Calibrated trade filter

`trading.min_prob_profit: 0.55` replaces `kappa`: a trade is taken only if its edge survives
the error band that 55% of the model's comparable past out-of-sample forecasts stayed
within (`models/calibrate.py`). No track record yet means no trade. Sensible values are
0.50 to 0.60; 0.50 already removes a model's systematic over-forecasting. On the synthetic
world it raises hit rate and profit per trade as p rises, but is not better than a tuned
`kappa` at the same number of trades, so it stays off by default.

## General news through Alpaca (the original design, not yet run on live data)

1. Put keys in `.env` on the GPU server (never in the repo):
   `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY`, `DATABENTO_API_KEY`, `NEWSALPHA_LLM_API_KEY`.
2. Serve a model: `vllm serve <model> --port 8000`.
3. Edit `configs/alpaca_llm.yaml`: set `model_cutoff` to the model's knowledge
   cutoff and keep `test_start` after it.
4. `newsalpha run --config configs/alpaca_llm.yaml`.

Run a few days first: the Alpaca adapter follows the public API docs but has
not yet been run against a live key.
