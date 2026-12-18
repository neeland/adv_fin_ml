# Free GPU platforms: what each one is good for in a swarm

| Platform | GPU | Free quota | Session cap | gpu-swarm role | How to start a worker |
|---|---|---|---|---|---|
| Kaggle | 2× T4 16 GB | ~30 GPU-h/week | 12 h (budget 11.5 h) | **Main worker.** Both GPUs via accelerate DDP | `gpu-swarm kaggle --slug you/swarm-worker -- --target …` or the notebook |
| Google Colab | T4 16 GB | dynamic, not guaranteed | 12 h, ~90 min idle timeout | Worker | `notebooks/swarm_worker.ipynb` |
| Lightning AI | T4 / A10G | ~15–22 credits/mo (~22 T4-h) | sleeps after 4 h idle (budget 3 h) | Worker (A10G uses bf16) | `gpu-swarm lightning --machine T4 -- --target …` |
| Paperspace Gradient | Quadro M4000 8 GB | unlisted, often full | 6 h (budget 5.5 h) | Slow worker: fp32, use `--micro-batch 2` | notebook |
| HF ZeroGPU | RTX PRO 6000 48 GB | 5 min/day, 60 s per call | — | **Eval/demo only** | `spaces/zerogpu_eval` |

## Gotchas
- **Kaggle**: internet and GPU need a phone-verified account. Secrets have to be *attached* to each
  kernel in the UI (Add-ons → Secrets). Kernels pushed with the API keep that setting across
  versions. Choose "GPU T4 x2" in the UI or with `--machine-shape`. The weekly quota resets
  on Saturday (UTC).
- **Colab**: the free tier may hand you no GPU, or take it back partway through a session. The
  swarm handles that: you lose at most one sync interval. Keep the tab in the foreground.
- **Lightning**: Studios start on a free CPU, then you hot-swap to a GPU. `gpu-swarm lightning`
  stops the Studio when the worker exits so credits aren't wasted. Put secrets in the teamspace
  settings.
- **Paperspace**: free notebooks are public, so never type keys into cells. Use project secrets
  or `getpass`. The M4000 has no fast fp16, so the example falls back to fp32.
- **ZeroGPU**: the Space must be public on the free tier, and the account must be more than 30
  days old with a verified email. It can't train.

## Rough throughput, SmolLM2-135M at seq 512 (order of magnitude only)
2×T4 ≈ 2× one T4. An A10G ≈ 2–3× a T4. An M4000 ≈ 0.2× a T4. The merge weight is proportional
to tokens processed (capped at 1×), so slow workers still help without dragging the model around.
