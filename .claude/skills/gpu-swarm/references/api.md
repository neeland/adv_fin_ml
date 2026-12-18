# Adding gpu-swarm to any PyTorch / accelerate training loop

```python
from accelerate import Accelerator
from gpu_swarm import Swarm, SwarmConfig

acc = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=accum)
model = AutoModelForCausalLM.from_pretrained(base)           # fp32 master weights

swarm = Swarm(SwarmConfig(target="you/my-swarm", wandb_project="gpu-swarm",
                          sync_every_s=30 * 60), hparams=vars(args))
info = swarm.join(model, tokenizer)   # BEFORE prepare; seeds the swarm if the repo is empty
if info.done:
    swarm.leave(model); return

model, opt = acc.prepare(model, opt)
raw = acc.unwrap_model(model)

while True:
    ...forward/backward/opt.step()...
    swarm.log({"train/loss": loss})                           # main rank only, safe on all
    if swarm.tick(raw, tokens=tokens_this_rank, loss=loss):   # EVERY rank, every optimizer step
        break                                                 # session budget / swarm stop / token goal
swarm.leave(raw)                                              # final sync + wandb.finish
```

`SwarmConfig` fields: `target` (HF repo id or `file:///dir`), `wandb_project` (None disables W&B),
`sync_every_s`, `sync_every_steps`, `budget_s` (defaults per platform), `exit_margin_s` (600),
`outer_lr` (0.7), `outer_momentum` (0.9), `nesterov`, `staleness_power` (0.5), `max_tokens`,
`worker_name`.

Repo layout written by the swarm:

```
swarm.json                 version, tokens, merges, workers{}, history[] (last 200 merges), stop/done flags
global/model.safetensors   fp32 global weights (named_parameters keys)
global/config.json, tokenizer files  ->  from_pretrained(repo, subfolder="global") works
outer/momentum.safetensors outer Nesterov buffer
```

Merge weight = `min(1, tokens / ref_tokens) / active_workers / (1 + staleness) ** staleness_power`,
where `ref_tokens` is the token count of the first merge and `active_workers` counts the workers
seen in the last two sync intervals.
