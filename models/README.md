# models/

Weights are not stored in git (see `.gitignore`). Either train them (see the main README) or download
the released archive and unpack it here:

```
models/
  expert/expert.zip          # stage 1: privileged imitation expert (residual actions)
  bc/bc_policy.zip           # stage 2: behaviour-cloned policy (absolute actions)
  finetune/<variant>/seed<k>/ckpt/step_*.zip, final.zip   # stage 3: fine-tuned policies
```

Download link: _added at release time (GitHub Release asset `models_v1.zip`)._
