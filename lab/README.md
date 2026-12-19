# Search-R1 Budget

基于 [Search-R1](https://github.com/PeterGriffinJin/Search-R1) 的成本感知多轮搜索实验。上游提供搜索环境、答案匹配和 GRPO 训练。本实验增加每条轨迹的真实搜索次数统计和可配置的训练奖励。上游源码遵循 Apache-2.0，原有版权与 Notice 随上游保留。

## 补丁怎么读

1. `search_r1/llm_agent/generation.py` 给每条轨迹记录 `executed_search_calls`。计数在最后一步仅生成答案、禁止发起检索之前截取。
2. `verl/trainer/main_ppo.py` 只对启用成本的训练奖励计算 `答案 EM − SEARCH_CALL_COST × 已执行检索次数`。验证仍用原始答案 EM。
3. 对比时保持基座、数据划分、采样参数、检索器及训练步数一致，至少报告答案 EM、平均搜索次数和每个随机种子的结果。

如果从补丁包运行，先检出已验证的上游基线，再应用补丁。已在改版仓库的代码无需再应用一次。

```sh
git clone https://github.com/PeterGriffinJin/Search-R1.git
cd Search-R1
git checkout 598e61bd1d36895726d28a8d06b3a15bed19f5d3
git apply /path/to/search-r1-budget.patch
```

按上游 README 安装环境、准备数据和检索服务，再启动两组训练。先按自己的设备与路径调整上游脚本配置，并分别保留实验输出。

```sh
SEARCH_CALL_COST=0 bash train_grpo.sh
SEARCH_CALL_COST=0.03 bash train_grpo.sh
```

成本只对 Search-R1 的 QA 奖励路径生效。已有外部 reward tensor 的路径仍使用其原始奖励。真实 LLM 和检索服务的训练结果尚未测量。

## CPU 教学实验

改版 Git 仓库里先进入 `lab/`。单独的实验包可直接在根目录执行。实验使用八状态表格策略和合成目录，验证基线奖励只看答案时能否靠猜测得分，以及加入证据和调用成本后策略是否学会先找目录再查字段。两组实验使用相同种子、采样量、剪切系数和评测任务，不需要 GPU。

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_lab
python train.py --reward outcome --output runs/outcome
python train.py --reward grounded --output runs/grounded
```

种子 42，评测集 128 条。同一种合成任务结构，不同书名和记录 ID。两列是各自训练结束后的贪心评估。

| 指标 | 答案奖励 | 证据及成本奖励 |
| --- | ---: | ---: |
| 答案正确率 | 49.22% | 100% |
| 答案正确且工具提供证据 | 0% | 100% |
| 平均工具调用次数 | 0 | 2 |

这个实验同时改变了证据项和成本项，因此只能比较两套奖励配方。表格策略可以观察任务类型及已获取的证据值。正式 Search-R1 补丁只添加搜索成本项，表格策略的结果不能外推到大模型或真实检索语料。
