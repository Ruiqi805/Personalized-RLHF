# PRISM 上的个性化 RLHF

[<kbd>English</kbd>](README.md) &nbsp; **简体中文**

一道历史题中的偏好信息，能怎样影响模型对新问题的回答？本项目用同一用户的另一道题来调整奖励，再通过在线 **GRPO** 微调 **Qwen3.5-0.8B**。

[方法与公式](docs/method.md) · [实验配置](experiment.json) · [实验结果与置信区间](results/README.md)

## 项目地图与入门

PRISM 偏好比较 → 共享特征 → 分组 NPMLE 奖励先验 → 用户历史后验 → GRPO 策略 → 本地评测（可选在线评审）。

| 想做什么 | 从这里开始 |
| --- | --- |
| 理解方法 | [方法与公式](docs/method.md) · [分组 NPMLE 求解器](grpg/grouped.py) |
| 查看实验结果 | [结果与不确定性](results/README.md) · [实验配置](experiment.json) |
| 跟踪数据和奖励准备 | [数据与提示](prism_policy_data.py) · [特征准备](prepare.py) · [奖励拟合](fit_reward.py) · [后验](reward.py) |
| 跟踪策略训练 | [训练入口](prism_grpo_train.py) · [策略与 LoRA](policy.py) · [GRPO 损失](learn.py) |
| 跟踪评测 | [生成回答](prism_policy_eval.py) · [本地或在线评审](prism_policy_judge.py) · [历史长度实验](prism_policy_history_audit.py) |

**只读：** 先看方法与结果，阅读无需配置环境。

**检查数据：** 按下文“环境与输入”安装依赖并获取 PRISM 训练和验证数据后，在仓库根目录运行 `python prism_policy_data.py`。该 CPU 检查验证数据划分、先验和提示；对记录的数据会显示 `Verified training prompts: 636 users: 280`。它不写入特征文件，特征由 `prepare.py` 生成。

**训练与评测：** `assets/prior.npz` 提供默认冻结的奖励参数，因此可以不重新拟合。按下文环境说明与步骤 2–3，准备 Qwen 模型、PRISM 数据和支持 BF16 的 CUDA GPU。策略评测需要训练产生的检查点；仓库不包含记录实验的 LoRA 权重。输出默认写入 `work/`，可能包含用户历史和回答，应妥善保管。

**在线评审可选：** 不加 `--online` 时，`prism_policy_judge.py` 生成本地奖励摘要。下文在线步骤使用 DashScope，可能产生费用，并发送历史、问题和回答；仅在允许共享这些数据时运行。

## 代码与实验的对应关系

奖励模型采用**按用户分组的非参数极大似然估计（NPMLE）**。GRPG 根据同一用户的多条偏好比较，同时估计粒子位置和混合权重。策略训练时，奖励模型的投影和群体先验保持冻结。每位用户的历史决定后验权重，GRPO 只更新策略的 LoRA 参数。

| 阶段 | 代码入口 | 实验记录 |
|---|---|---|
| 学习共享特征 | [编码器](encoder.py) · [RFM 训练](fit_reward.py) | 280 位训练用户，6,229 对偏好，32 维特征 |
| 拟合奖励模型并适配用户 | [GRPG 求解器](grpg/grouped.py) · [后验更新](reward.py) · [奖励模型评测](evaluate_reward.py) | 64 个粒子，半径 1，历史权重 1 |
| 微调策略 | [提示构造](prism_policy_data.py) · [LoRA](policy.py) · [采样](prism_replay.py) · [损失](learn.py) · [训练入口](prism_grpo_train.py) | 636 道题，100 次更新，12,736 个采样回答 |
| 比较检查点 | [生成回答](prism_policy_eval.py) · [四维评审](prism_policy_judge.py) · [MIPO](prism_policy_mipo.py) · [P-GenRM](prism_policy_onepair_eval.py) | 20 位验证用户，每人一道题 |
| 对照人工偏好 | [历史长度实验](prism_policy_history_audit.py) | 11 位训练用户，22 对留出偏好 |

**验证结果。** 第 60 步的奖励最高。第 20 步对基座的胜率最高，为 67.5%。按用户重采样得到的 95% 区间为 50%–85%，包含平局水平，20 人验证结果还不足以确认稳定提升。

## 环境与输入

使用 Python 3.11 和支持 BF16 的 CUDA 显卡。策略代码在 PyTorch 2.11.0+cu128 和 Transformers 5.9.0 下做过检查。CUDA 图采样依赖 Qwen 的缓存实现。请在仓库根目录运行命令，保留 Python 的断言检查。

```bash
python -m pip install -r requirements.txt
```

按原始来源的使用条款准备以下文件。

- [Qwen3.5-0.8B 模型](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。将配置、分词器、对话模板和权重放到 `models/Qwen3.5-0.8B/`，也可以用 `QWEN_DIR` 指定目录。
- [PRISM Personalized 数据集](https://huggingface.co/datasets/MichaelR207/prism_personalized_0125/tree/a03cab5122c397f1307ed092423a05732cc2aa93)。将 `train-00000-of-00001.parquet` 和 `validation-00000-of-00001.parquet` 放到 `data/`，也可以用 `PRISM_DIR` 指定目录。评测奖励模型的测试集表现时，还需准备 `test-00000-of-00001.parquet`。

输出目录默认为 `work/`，可用 `PRISM_WORK` 修改。目录中有用户历史、生成回答和训练状态，请保留在本地。

## 1. 选择奖励模型参数

默认读取原实验的[冻结参数](assets/prior.npz)，只包含共享投影、粒子位置与权重。使用这份参数可以直接进入第 2 步。

如需重新拟合，先确保没有设置 `PRISM_PRIOR`，再依次运行以下命令。

```bash
python fit_reward.py rfm
python fit_reward.py grpg
```

第一条命令用 6,000 步 SGD 训练共享投影和训练用户向量。第二条命令根据用户分组似然拟合粒子位置和权重。若要让后续步骤使用新参数，请将 `PRISM_PRIOR` 设为 `work/reward/prior.npz` 的绝对路径。加载器会用同一目录下的 `grpg.json` 校验文件。原实验达到外层迭代上限时尚未满足收敛条件，详见[拟合记录](docs/method.md)。

## 2. 准备数据并微调

```bash
python prism_policy_data.py
python prepare.py
python prism_grpo_train.py
```

首条命令在 CPU 上检查用户划分、先验和 636 条训练提示的摘要。第二条命令重建偏好对的特征差。需要评测奖励模型时，将第二条命令改成 `python prepare.py --include-test`，然后运行 `python evaluate_reward.py`。

训练器按原计划的 120 步计算预热长度，在实际记录的第 100 步停止。重复运行训练命令会从 `latest.pt` 续训。每次实验在 `work/runs/` 下保存训练计划、采样缓存、LoRA 参数和最终的 `verified.json`。独立重跑时请使用新的输出目录。

## 3. 本地评测

```bash
python prism_policy_eval.py
python prism_policy_judge.py
```

这两条命令以贪心解码生成回答，计算本地奖励，并将汇总写入 `validation_pilot_20/local_summary.json`。四维联合评审包含第 78 步。[报告表格](results/README.md)沿用原汇报的行选择，列出基座和十个训练检查点。

## 4. 可选的在线评审

以下命令会向 DashScope 发送历史、问题和回答，可能产生费用。最后一条会使用人工标注的训练样本。仅在数据允许共享时设置环境变量 `DASHSCOPE_API_KEY` 并运行。第一条命令生成 MIPO 所需的汇总。

```bash
python prism_policy_judge.py --online
python prism_policy_mipo.py --online
python prism_policy_onepair_eval.py --online --report
python prism_policy_history_audit.py --online
```

成对评审使用 [P-GenRM 提示词](https://github.com/Tongyi-ConvAI/Qwen-Character/blob/main/Character-GenRM/inference/PROMPTS.py)，仓库保留[模板](pgenrm_templates.json)和[格式修正代码](prism_policy_pgenrm_original.py)。三套评审均使用 Qwen3.8-Flash。[汇总结果](results/README.md)可以离线查看。重新编码、采样和在线评分可能产生数值差异。
