# From preference pairs to policy updates

## Reward model

A frozen Qwen3.5-0.8B encoder provides the final EOS state $h(s,a)$ for a conversation and answer. The shared feature map is $\phi(s,a)=Wh(s,a)$, where $W$ maps 1,024 dimensions to 32. The fit used 6,229 strict preference pairs from 280 PRISM training users. It optimized the projection and one vector per training user by pairwise logistic loss with SGD (6,000 updates, batch 32, learning rate 0.01, seed 42).

For a preferred answer and its alternative, let $x=\phi(s,a^+)-\phi(s,a^-)$. The GRPG fit estimates a population distribution over 64 vectors $c_k$ in the unit ball with nonnegative weights $w_k$ summing to one. It maximizes the following grouped log likelihood by alternating weight and particle updates.

$$
\sum_u \log \left(\sum_k w_k\prod_{i\in u}\sigma(x_i^\top c_k)\right).
$$

[fit_reward.py](../fit_reward.py) learns the shared map and fits the grouped nonparametric maximum likelihood estimate (NPMLE). The [GRPG solver](../grpg/grouped.py) optimizes mixture weights with SLSQP and updates all particle locations by projected steps of size 0.01. The saved fit made 5,440 location updates and reached the 10-block limit. All weight solves reported success. The outer convergence criterion was unmet and the last weight KKT residual was approximately $2.04\times 10^{-5}$.

[prepare.py](../prepare.py) rebuilds pair differences with [encoder.py](../encoder.py). The original feature extraction recorded Transformers 5.25.1. Re-encoding with the policy environment may cause small differences. The validation and test splits contain 1,461 and 8,540 eligible comparisons from 65 and 376 users respectively. For each user, [evaluate_reward.py](../evaluate_reward.py) rotates one history question, excludes target pairs from that conversation or with identical context, and averages over targets, histories and then users. Predictive accuracy uses the mixture of choice probabilities. Scalar accuracy uses the sign of the posterior mean margin. Both give half credit to ties.

## One history question per target

[prism_policy_data.py](../prism_policy_data.py) groups 4,070 training questions by user, conversation and context. A seeded shuffle samples 636 distinct targets across all 280 users. Each target receives a different conversation from that user, excluding a repeated context or normalized final question. The system message includes every eligible preference pair for that one history question. The target's labeled answers are withheld during rollout and scoring. The earlier population fit used all eligible training pairs, including those associated with policy targets.

For the $m$ pairs of the history question, [reward.py](../reward.py) averages log likelihoods before normalizing across particles. This gives each question a fixed evidence weight.

$$
q_k \propto w_k \exp\left(\frac{1}{m}\sum_{i=1}^m \log\sigma(x_i^\top c_k)\right),
\qquad R(s,a)=\phi(s,a)^\top\sum_k q_k c_k.
$$

Only the target context and candidate enter the reward encoder. The history determines the posterior weights. The GRPO update uses the scalar reward.

## Online GRPO

[policy.py](../policy.py) freezes the BF16 base and trains 12,779,520 FP32 LoRA parameters (rank 32, alpha 64, dropout 0). The seven projection names are in [experiment.json](../experiment.json). Thinking is disabled.

[prism_grpo_train.py](../prism_grpo_train.py) samples eight answers per prompt with temperature 1, top-p 1, top-k disabled and a 2,048-token limit. The first update uses regular generation. Subsequent updates use [CUDA graph replay](../prism_replay.py). Each prompt group receives standardized advantages using the population standard deviation. A standard deviation at or below $10^{-10}$ gives zero advantages.

[learn.py](../learn.py) averages the loss over valid completion tokens including EOS, then equally over replies and prompts. It computes reference log probabilities with adapters disabled. For $d=\log\pi_{\rm ref}-\log\pi_\theta$, the KL penalty is $0.04(\exp(d)-d-1)$. The implementation takes one optimizer step per fresh batch. The old log probability is a detached copy of the current one, so the forward ratio is one and clipping at 0.2 is inactive.

AdamW uses a peak learning rate of $10^{-5}$, six warmup steps, betas (0.9, 0.999), epsilon $10^{-8}$, weight decay 0.01 and gradient norm cap 1. The original schedule specified 120 updates over three epochs. The recorded run stopped at step 100. Batches contain 16 prompts, except the final 12-prompt batch of each complete epoch. Two complete passes and 20 further batches yield 1,592 prompt visits and 12,736 sampled answers.

## Validation

[prism_policy_eval.py](../prism_policy_eval.py) selects 20 of 65 validation users with seed 20261218. Each user contributes one target and one separate history question, fixed across checkpoints. [prism_policy_judge.py](../prism_policy_judge.py) aggregates local rewards and optionally grades the complete candidate set. Changing that set can change the grades. The [reported table](../results/README.md) uses all 12 policies in one evaluation.

