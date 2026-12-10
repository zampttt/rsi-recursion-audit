# rsi-recursion-audit

Experiment code for studying recursive self-improvement ("does an improved system get better at improving?").

This repository contains only the main experiment scripts (drivers, orchestration, analysis). Agent code generated during experiments, datasets, logs and results are not included.

## Dependency: HyperAgents

The experiments run on top of [facebookresearch/HyperAgents](https://github.com/facebookresearch/HyperAgents) (CC BY-NC-SA 4.0), which is not included here. Check it out at commit `59a68f672dfb92c74aeb7e61535d776fb36e172d` into `runs/_btr_mvp_20261125/src/`, then apply the local changes:

```bash
git clone https://github.com/facebookresearch/HyperAgents runs/_btr_mvp_20261125/src
cd runs/_btr_mvp_20261125/src
git checkout 59a68f672dfb92c74aeb7e61535d776fb36e172d
git apply ../../../patches/hyperagents_generate_loop.patch
```
