# Transformer 中英机器翻译实验

本项目实现了基于 PyTorch `nn.Transformer` 的中英机器翻译系统，包含数据准备、双向训练、BLEU 评测、预测导出、训练曲线和交互式翻译页面。本目录保留最终展示版本。

## 保留成果

- 中译英权重：`outputs/zh2en_strategy_base_node13_20260521/best.pt`
- 英译中权重：`outputs/en2zh_strategy_base_node13_20260521/best.pt`
- 指标文件：两个最终权重目录下的 `metrics.json`、`eval_metrics.json`
- 预测样例：两个最终权重目录下的 `sample_translations.json`
- 报告图表：`docs/report_figures_strategy/`
- 最终报告：`reports/实验4_基于Transformer的神经机器翻译实验报告.docx`
- 汇报文件：`reports/实验4_基于Transformer的神经机器翻译汇报.pptx`

最终结果中，`zh2en` baseline 测试 BLEU 为 `14.8020`，`en2zh` baseline 测试 BLEU 为 `13.6756`。

## 项目结构

```text
Transformer/
├── app.py
├── prepare_data.py
├── train.py
├── translate.py
├── plot_metrics.py
├── environment.yml
├── data/
├── docs/
├── outputs/
├── reports/
├── scripts/
└── src/
```

## 环境要求

推荐先用 `environment.yml` 创建基础 Conda 环境，再安装 `requirements-node14.txt` 中的补充 pip 依赖：

```bash
cd /data6/home/zhangmingsen2025/DeepLearing/Transformer
conda env create -f environment.yml
conda activate Transformer
pip install -r requirements-node14.txt
```

主要运行依赖如下：

- Python 3.8
- PyTorch 1.10、torchvision 0.11、CUDA Toolkit 11.3（GPU 训练/评估推荐）
- `numpy`、`matplotlib`、`tqdm`、`pyyaml`
- `sentencepiece`（交互式分词与数据准备）
- `sacrebleu==2.4.2`（BLEU 评测）
- `streamlit<1.38`（交互翻译页面）

如在 `node14` 上直接求解 Conda 环境失败，可优先参考 `scripts/create_node14_env.sh` 克隆已验证环境，再执行上面的 pip 安装步骤。

## 数据准备

```bash
python prepare_data.py --data-root data --cache-dir .cache
```

脚本会准备中英平行语料、词表、训练集、验证集和测试集。目录中已保留处理后的 `data/processed/`，可直接用于评估和展示。

## 评估最终模型

```bash
python train.py --direction zh2en --data-root data --output-dir outputs/zh2en_strategy_base_node13_20260521 --eval-only --checkpoint outputs/zh2en_strategy_base_node13_20260521/best.pt --device auto
```

```bash
python train.py --direction en2zh --data-root data --output-dir outputs/en2zh_strategy_base_node13_20260521 --eval-only --checkpoint outputs/en2zh_strategy_base_node13_20260521/best.pt --device auto
```

## 批量翻译

```bash
python translate.py --direction zh2en --checkpoint outputs/zh2en_strategy_base_node13_20260521/best.pt --input-file data/processed/zh2en/test_sources.txt --output-file outputs/zh2en_strategy_base_node13_20260521/manual_predictions.txt --device auto
```

## 交互展示

```bash
streamlit run app.py
```

页面支持选择翻译方向、选择最终权重、输入文本并查看翻译结果。本目录保留双向最终展示权重。
