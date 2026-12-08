# benchmark/

Kunpeng CPU 920F 的两套评测入口，定位不同，互不替代。

## ais_bench/ — 单套件、官方口径

`benchmark.sh` 基于 ais_bench，一次只跑一个套件，产物是可对照官方数字的 summary。
共 6 个套件：gsm8k / mmlu / gpqa / aime26 / sharegpt / aisbench。

```bash
bash benchmark/ais_bench/benchmark.sh gsm8k     # GSM8K few-shot
bash benchmark/ais_bench/benchmark.sh mmlu      # MMLU
bash benchmark/ais_bench/benchmark.sh gpqa      # GPQA-diamond accuracy
bash benchmark/ais_bench/benchmark.sh aime26    # AIME2026 accuracy
bash benchmark/ais_bench/benchmark.sh sharegpt  # ShareGPT 吞吐
bash benchmark/ais_bench/benchmark.sh aisbench  # ais_bench perf
```

所有结果固定写到 `benchmark.sh` 同级的 `logs/<suite>/<YYYYMMDD>/<HHMMSS>/`，
与 eval_router 的 `logs/<YYYYMMDD>/<HHMMSS>/` 同构（不受执行目录或环境变量影响）：

```
logs/
├── gsm8k/20261208/151800/{run.log,result.txt}
├── mmlu/20261208/151800/{run.log,result.jsonl}
├── sharegpt/20261208/151800/run.log
├── gpqa/20261208/20261208_151800/...      # ais_bench 自己追加时间戳目录
├── aime26/20261208/20261208_151800/...
└── aisbench/20261208/20261208_151800/...
```

不再使用 `ais_acc_outputs/` 这一级，也不会写到当前工作目录。

## eval_router/ — 多套件并发、压测口径

`run_all.sh` 直连 router，10 个套件并行跑，带实时进度表、断点续跑和错误日志。

```bash
bash benchmark/eval_router/run_all.sh                    # 全量
bash benchmark/eval_router/run_all.sh --limit 100        # 冒烟
bash benchmark/eval_router/run_all.sh -f --suites gpqa   # 前台，只看 gpqa
bash benchmark/eval_router/run_all.sh stop               # 停掉后台任务
bash benchmark/eval_router/run_all.sh continue           # 续跑未完成的请求
```

套件的数据集、题量、输出长度、并发和输入长度上限统一在
`benchmark/eval_router/config/suites.json` 配置；命令行参数优先级高于它。

## 数据集准备（eval_router 用）

数据集**不随仓库提供**，需要自己下载后放到 `benchmark/eval_router/data/`
（即 `suites.json` 的 `data_dir` 默认值）。需要的文件与下载来源：

| 文件 | 来源（hf-mirror.com 镜像） |
|---|---|
| `gsm8k_test.parquet` | [openai/gsm8k](https://hf-mirror.com/datasets/openai/gsm8k)，config `main`，split `test` |
| `arc_challenge_test.parquet` | [allenai/ai2_arc](https://hf-mirror.com/datasets/allenai/ai2_arc)，config `ARC-Challenge`，split `test` |
| `aime_2024.parquet` | [Maxwell-Jia/AIME_2024](https://hf-mirror.com/datasets/Maxwell-Jia/AIME_2024)，split `train` |
| `mmlu_test.parquet` | [cais/mmlu](https://hf-mirror.com/datasets/cais/mmlu)，config `all`，split `test` |
| `mmlu_pro_test.parquet` | [TIGER-Lab/MMLU-Pro](https://hf-mirror.com/datasets/TIGER-Lab/MMLU-Pro)，split `test` |
| `hellaswag_val.parquet` | [Rowan/hellaswag](https://hf-mirror.com/datasets/Rowan/hellaswag)，split `validation` |
| `bbh_<task>.parquet` | [lukaemon/bbh](https://hf-mirror.com/datasets/lukaemon/bbh)，每个 task 一个 config（27 个） |
| `lcb_test.jsonl` | [livecodebench/code_generation_lite](https://hf-mirror.com/datasets/livecodebench/code_generation_lite)（字段 `question_id/question_content/starter_code/public_test_cases`，一行一题） |
| `longbench_v2.json` | [THUDM/LongBench-v2](https://hf-mirror.com/datasets/THUDM/LongBench-v2)，仓库内 `data/data.json`，导出为 JSON 数组（字段见 `load_lbv2`） |
| `gpqa_diamond.csv` | [Idavidrein/gpqa](https://hf-mirror.com/datasets/Idavidrein/gpqa)（需同意条款），或用 `$DATASET_PATH/aisbench/gpqa/gpqa_diamond.csv` |

链接均使用 hf-mirror.com；要用官方源把 `hf-mirror.com` 换回 `huggingface.co`
并设置 `HF_ENDPOINT`。前 6 个是标准 parquet 导出：

```python
from datasets import load_dataset
load_dataset("openai/gsm8k", "main", split="test").to_parquet("gsm8k_test.parquet")
load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").to_parquet("arc_challenge_test.parquet")
load_dataset("Maxwell-Jia/AIME_2024", split="train").to_parquet("aime_2024.parquet")
load_dataset("cais/mmlu", "all", split="test").to_parquet("mmlu_test.parquet")
load_dataset("TIGER-Lab/MMLU-Pro", split="test").to_parquet("mmlu_pro_test.parquet")
load_dataset("Rowan/hellaswag", split="validation").to_parquet("hellaswag_val.parquet")
```

或用命令行只下载原始文件：

```bash
huggingface-cli download openai/gsm8k --repo-type dataset --local-dir gsm8k_raw
huggingface-cli download THUDM/LongBench-v2 --repo-type dataset --local-dir longbench_v2_raw
```

`longbench_v2_token_len.json` 可选：没有时按 ~4 char/token 估算上下文长度，
要精确过滤可自行用 tokenizer 生成 `{_id: token_count}` 映射。

`run_all.sh` 只在本机恰好存在旧的 `<repo>/eval_results/data/` 时会顺带补拷
缺失文件，不能当作获取数据的途径。数据集和 `benchmark/ais_bench/logs/`
下的产物体积较大，请自行配置忽略规则，不要提交。
