# inteyvat-alignments

独立的多语词/短语对齐仓库（代码 + 模型权重），支持脱离 `Inteyvat-Wiki-data` 单独运行推理、银标采集、训练与评测。

## 目录结构

```text
.
├── build_alignments.py          # 推理与导出引擎（SaT 分句 + 正交惩罚 DP + LaBSE+<NULL> + UOT + gdfa）
├── train_alignments.py          # 银标采集 / 通用微调 / 评测 CLI（label / train / eval）
├── train_null.py                # LaBSE + 显式 <NULL> 门控头训练脚本（含 han_cov 覆盖率门控）
├── models/
│   └── labse-qwen4-sft-14l/     # 当前最优 14 语种权重（Git LFS 管理 *.safetensors / *.pt）
├── requirements.txt
└── pyproject.toml
```

## 当前默认模型与最优参数

- **模型**：`models/labse-qwen4-sft-14l`（`LaBSE` 6–9 层均值 + `NullGateHead` 显式 `<NULL>` 门控，7,287 条清洗补齐银标训练）
- **解码参数**：`--layers 6,7,8,9 --decode gdfa --uot-tau 5.0 --uot-temp 0.7 --uot-iters 12 --threshold 2.0 --top-k 1 --null-bias 0.0 --null-bidir --sentence-splitter sat --sat-model sat-3l-sm`
- **基准表现**：14 语种召回 `364/364 (100.0%)` · 未见并列列表碰撞 `3/1364 (0.22%)` · `AvgW=1.10` / `Ge3=0.9%` · Snezhnaya EN `19/19` · EN `血王女=['Knyazhna of Blood']`

## 安装

```bash
git lfs pull
pip install -r requirements.txt
```

## 独立使用示例

### 1. 导出对齐文件

```bash
python build_alignments.py \
  --data-root /path/to/wiki/data \
  --model models/labse-qwen4-sft-14l \
  --layers 6,7,8,9 \
  --decode gdfa \
  --uot-tau 5.0 --uot-temp 0.7 --uot-iters 12 \
  --threshold 2.0 --top-k 1 \
  --null-bias 0.0 --null-bidir \
  --sentence-splitter sat --sat-model sat-3l-sm \
  --langs all --categories all --gzip \
  --cache .cache/alignments-cache.json
```

### 2. 训练 `LaBSE + <NULL>` 模型

```bash
python train_null.py \
  --data /path/to/silver-v4.jsonl \
  --output models/labse-qwen4-sft-14l \
  --base sentence-transformers/LaBSE \
  --epochs 4 --batch-size 8 --w-null 0.25 --null-cov-gate 0.70
```

### 3. 银标采集与评测

```bash
python train_alignments.py label --data-root /path/to/wiki/data --output .cache/silver.jsonl
python train_alignments.py eval  --data-root /path/to/wiki/data --model models/labse-qwen4-sft-14l
```
