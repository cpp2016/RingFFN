# 归档说明

> 这是项目早期的第二套实现（PyTorch/MPS + TinyCorpus）的实验日志。它验证了双语数据管线、稀疏 FFN 的数值正确性和 lm-eval 接入，但只训练了 4 层 `d=256`、约 82 万 tokens，**不构成方法结论**。
>
> 正式结论来自 MLX 实现上的 0.5B-token 配对实验，见 [`technical-report.zh.md`](technical-report.zh.md)。本文件中的"10B tokens/模型"是当时的计划误述；正式预算是每模型 2.2B tokens，10B 只是候选语料池。
>
> 文中 `src/ringffn/`、`configs/`、`scripts/` 等路径仍然有效。

# RingFFN 实验日志（PyTorch / TinyCorpus 轨）

## 2026-11-26

### 环境
- Mac Studio M4 Max：16 CPU（12P+4E）、40 GPU、64 GB 统一内存。
- 磁盘约 740 GiB 可用，交流电源。
- 系统 Python 3.9.6；uv 管理 Python 3.12.15 可用。
- 初始无 NumPy / PyTorch / datasets / lm-eval。

### 实验路线
1. TinyCorpus 冒烟：验证双语数据、RingFFN 前向/反向、MPS 训练与 lm-eval 接入。
2. 自建 10B 双语语料池：6B FineWeb-Edu + 3B CCI3-HQ + 1B 许可友好代码；正式每个模型只采样 2.2B tokens，A/B/C 使用相同样本与顺序。
3. 正式训练：同骨架、同 tokenizer、同数据顺序，先 A/B/C；补 D/F 与消融。
4. 评测：中英文零样本 benchmark + 单层/整模型延迟、吞吐、显存。
5. 汇总多种子结果，给出同参数与等延迟结论。

### 当前状态
- [x] 仓库资源摸底。
- [ ] 建立 Python 环境与项目骨架。
- [ ] 下载 TinyCorpus 冒烟子集。
- [ ] 实现并校验 dense / B / C FFN。
- [ ] 跑通 MPS 冒烟训练。
- [ ] 跑通 lm-eval。
- [ ] 构建 10B 双语语料池，并冻结每模型 2.2B tokens 的采样清单。
- [ ] 正式实验。

### 待记录问题
- **正式训练算力瓶颈（需用户决策）**：目标 12 层、d=768、84.8M 参数模型，MPS BF16、batch=1、seq=1024 的复核吞吐为 A 约 9.39k tokens/s、C 约 5.88k、B 约 2.32k。原文档正式预算是每模型 2.2B tokens，不是 10B；10B 只是候选语料池。2.2B tokens 单种子 A/B/C 合计约 18 天，3 个配对种子约 54 天。B 已从 grouped bmm 改为 MPS COO sparse，仍受本地硬件限制。此前“10B tokens/模型”的表述是我把语料池规模误当成了训练预算，现已纠正。
- Hugging Face 官方端点直连超时；已改用 `https://hf-mirror.com`，lm-eval 的 HellaSwag 5 条冒烟评测通过。

### 已完成冒烟（TinyCorpus 首个分片，20M train + 2M val，4 层 d=256 同参数模型，819k tokens）
- A dense：best val loss 7.7117，约 64.0k tokens/s。
- C block ring：best val loss 7.8066，约 39.0k tokens/s。
- B row ring：best val loss 7.8245，稀疏优化前约 12.9k tokens/s；仅验证 pipeline，不构成方法结论。
- B/C/D 前向、输入梯度、权重梯度与稠密参照一致；目标 FFN 参数量 A=B=C=2,654,208，F=2,672,640。
- lm-eval + 自定义 HF 模型 + 双语 SentencePiece tokenizer 已跑通；HellaSwag limit=5 输出正常。
