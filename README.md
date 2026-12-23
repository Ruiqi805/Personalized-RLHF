# Personalized RLHF on PRISM

**English** &nbsp; [<kbd>简体中文</kbd>](README.zh-CN.md)

How can one example of a user's preferences guide a language model? We use one history question to personalize the reward for each new answer, then fine-tune **Qwen3.5-0.8B** on PRISM with online **GRPO**.

[Method and equations](docs/method.md) · [Experiment configuration](experiment.json) · [Results and uncertainty](results/README.md)

## Project map and first steps

PRISM comparisons → shared features → grouped NPMLE reward prior → user-history posterior → GRPO policy → local evaluation (with optional online judging).

| If you want to... | Start here |
| --- | --- |
| Understand the method | [Method and equations](docs/method.md) · [Grouped NPMLE solver](grpg/grouped.py) |
| Inspect recorded results | [Results and uncertainty](results/README.md) · [Experiment configuration](experiment.json) |
| Follow data and reward preparation | [Data and prompts](prism_policy_data.py) · [Feature preparation](prepare.py) · [Reward fit](fit_reward.py) · [Posterior](reward.py) |
| Trace policy training | [Trainer](prism_grpo_train.py) · [Policy and LoRA](policy.py) · [GRPO loss](learn.py) |
| Trace evaluation | [Generate answers](prism_policy_eval.py) · [Local or online judge](prism_policy_judge.py) · [History audit](prism_policy_history_audit.py) |

**Read only:** Start with the method and results; no environment is needed to read them.

**Check data:** After installing dependencies and obtaining PRISM training and validation data as described in Setup, run `python prism_policy_data.py` from the repository root. This CPU check validates the split, prior and prompts; for the recorded data it reports `Verified training prompts: 636 users: 280`. It does not write feature files; `prepare.py` does that.

**Train and evaluate:** `assets/prior.npz` supplies the default frozen reward parameters, so refitting is optional. Follow Setup and steps 2–3 below with the Qwen model, PRISM data and a BF16-capable CUDA GPU. Policy evaluation needs checkpoints produced by training; the recorded LoRA weights are not included. Outputs default to `work/` and may contain user histories and answers; keep them private.

**Online judging is optional:** Without `--online`, `prism_policy_judge.py` produces a local reward summary. The online steps below use DashScope, may incur charges, and send histories, questions and answers; run them only when sharing those data is permitted.

## How the code fits together

The reward model uses **grouped nonparametric maximum likelihood (NPMLE)**. Its GRPG solver learns both particle locations and mixture weights from comparisons grouped by user. During policy training, the reward parameters stay frozen. The user's history changes the posterior weights, and GRPO updates only the policy's LoRA adapters.

| Stage | Entry points | Recorded experiment |
|---|---|---|
| Learn shared features | [Encoder](encoder.py) · [Fit RFM](fit_reward.py) | 280 training users, 6,229 pairs, 32 features |
| Fit and personalize the reward | [GRPG solver](grpg/grouped.py) · [Posterior](reward.py) · [Reward evaluation](evaluate_reward.py) | 64 particles, radius 1, history weight 1 |
| Fine-tune the policy | [Prompts](prism_policy_data.py) · [LoRA](policy.py) · [Sampling](prism_replay.py) · [Loss](learn.py) · [Trainer](prism_grpo_train.py) | 636 prompts, 100 updates, 12,736 responses |
| Evaluate checkpoints | [Generate answers](prism_policy_eval.py) · [Four dimensions](prism_policy_judge.py) · [MIPO](prism_policy_mipo.py) · [P-GenRM](prism_policy_onepair_eval.py) | 20 validation users, one question each |
| Check the judge against human choices | [History-length experiment](prism_policy_history_audit.py) | 22 held-out comparisons from 11 training users |

**Validation finding.** Reward peaked at step 60. The highest pairwise win rate against the base policy was 67.5% at step 20. Its 95% bootstrap interval was 50–85%, so the 20-user pilot does not establish a reliable improvement.

## Setup

Use Python 3.11 and a CUDA GPU with BF16 support. The policy implementation was checked with PyTorch 2.11.0+cu128 and Transformers 5.9.0. CUDA graph replay uses Qwen cache internals. Run from the repository root with assertions enabled.

```bash
python -m pip install -r requirements.txt
```

Obtain the following inputs from their original sources under the applicable terms.

- [Qwen3.5-0.8B snapshot](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). Place the configuration, tokenizer, chat template and weights in `models/Qwen3.5-0.8B/` or set `QWEN_DIR` to the snapshot folder.
- [PRISM Personalized](https://huggingface.co/datasets/MichaelR207/prism_personalized_0125/tree/a03cab5122c397f1307ed092423a05732cc2aa93). Put `train-00000-of-00001.parquet` and `validation-00000-of-00001.parquet` in `data/` or set `PRISM_DIR`. For held-out reward evaluation, also supply `test-00000-of-00001.parquet`.

The default output root is `work/`. Set `PRISM_WORK` to choose another location. Keep this directory private because it includes user histories, generated answers and fitted states.

## 1. Choose the reward parameters

By default, the policy uses the [frozen parameters from the recorded run](assets/prior.npz). This file contains only the shared projection, particle locations and weights. To use those parameters, proceed to step 2.

To refit the same model, run both stages with `PRISM_PRIOR` unset.

```bash
python fit_reward.py rfm
python fit_reward.py grpg
```

The first command fits the shared projection and training-user vectors for 6,000 SGD steps. The second estimates particle locations and weights under the grouped likelihood. Set `PRISM_PRIOR` to the absolute path of `work/reward/prior.npz` for all subsequent commands to use your refit. The loader checks it against the adjacent `grpg.json`. The recorded fit reached the outer iteration limit before meeting the convergence criterion. See [fit details](docs/method.md).

## 2. Prepare data and train

```bash
python prism_policy_data.py
python prepare.py
python prism_grpo_train.py
```

The CPU data check verifies the split, prior and digest of the 636 prompts. Preparation rebuilds the feature differences. To include the optional reward-model test, use `python prepare.py --include-test` in place of `python prepare.py`, then run `python evaluate_reward.py`.

The trainer keeps the original 120-update schedule for warmup and stops at the recorded step 100. Rerun the training command to resume from `latest.pt`. Under `work/runs/` each run stores the plan, rollout cache, LoRA snapshots and a final `verified.json`. Use a fresh output root for an independent run.

## 3. Evaluate policies

```bash
python prism_policy_eval.py
python prism_policy_judge.py
```

These commands generate greedy answers, score them locally and write `validation_pilot_20/local_summary.json`. The four-dimension grading set includes step 78. The [reported tables](results/README.md) show Base and ten trained checkpoints, preserving the original row selection.

## 4. Optional external grading

The commands below send histories, questions and answers to DashScope and may incur charges. The last command uses human-labeled training examples. Run only when permitted to share these data, with `DASHSCOPE_API_KEY` set in the environment. The first grading command produces the summary used by the MIPO script.

```bash
python prism_policy_judge.py --online
python prism_policy_mipo.py --online
python prism_policy_onepair_eval.py --online --report
python prism_policy_history_audit.py --online
```

The pairwise judge uses the [P-GenRM prompt source](https://github.com/Tongyi-ConvAI/Qwen-Character/blob/main/Character-GenRM/inference/PROMPTS.py) recorded in [the template file](pgenrm_templates.json) with [format corrections](prism_policy_pgenrm_original.py). All three judge protocols use Qwen3.8-Flash. The [aggregate results](results/README.md) can be read offline. Regenerated features, sampling and external judge outputs can vary.
