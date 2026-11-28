# QEMF-MDA 冷启动开发（2026-11-28）

已完成新 miRNA、新药物在 MiDrug/MDR/MDS 上的三轮五折实验，覆盖抽样 AUC/AP 和完整候选排序。新 miRNA 分类在三个数据集上均超过现有可复核对照；药物方向和部分排序指标尚未全部最佳。结果、退步项目及覆盖边界见 [中文实验报告](reports/REPORT.md)。

开发代号 QEMF-MDA-CS 对应 `final_round/` 中已经按验证集锁定的融合，未根据测试结果挑选三个开发版本中的最高值。三轮的代码、protocol、选择文件和选择锁均保留。已知历史划分上的实验属于探索性开发，确认性结论需要新的固定实体分组。

文件与入口：

- `profile_transfer.py`、`entity_masking.py`：训练关联谱迁移与整实体掩蔽表示。
- `neural_round/neural_cold.py`：物理删去伪冷实体全部目标/反向边的神经解码器训练。
- `final_round/final_fusion.py`：验证集固定的分类与排序融合。
- `validation/*_selection.json`、`neural_round/validation/*_selection.json`、`final_round/validation/*_selection.json`：各折选定配方。
- `final_round/results/*_scores.npz`：完整候选原始得分；`entities` 为冷实体 ID，列索引为相反类型的候选 ID，`fusion_auc` 与 `fusion_ranking` 分别对应分类与排序配置。
- 各轮 `reports/`：逐折分类、逐实体排序、均值、参考比较与得分 SHA256。
- `provenance/`：旧 pilot、锁定快照、初版聚合和失败记录。

输入依赖为 `/data1/licheng/incrd-hg/outputs/m123_experiments_20261007` 的固定划分与原始 QEMF 权重，以及 `outputs/m123_strengthening_20261007` 的已有 drug-coldmask 权重。归档对照只读使用论文仓库的 `source_data/`。路径及哈希见 `protocol.json` 和各轮 `reports/audit.json`。固定权重、缓存、完整候选得分和搜索轨迹保留在本机并被本目录 `.gitignore` 排除；它们没有被删除，独立 checkout 需要同一组外部输入和本机实验产物。

已有结果的重新聚合与报告生成：

```bash
cd /data1/licheng/incrd-hg/iNcRD-HG/improve/research/qemf_coldstart_20261128
QEMF_PY=/data1/licheng/miniconda3/envs/ncRNAdrug/bin/python
"$QEMF_PY" aggregate.py
"$QEMF_PY" neural_round/aggregate_neural.py
"$QEMF_PY" final_round/aggregate_final.py
"$QEMF_PY" summarize.py
```

完整候选预测可使用已冻结入口，例如：

```bash
"$QEMF_PY" final_round/final_fusion.py evaluate --kind rna --dataset MDR --fold 0
```

该命令重算并写入对应折的得分和指标，执行前会核对代码和选型哈希。完成后的实验不应在原目录重跑 `select` 或移除选择锁；新的开发轮次应另建目录。

分类主比较使用原始得分，历史概率饱和差异另见 `reports/probability_saturation_summary.csv`。新 miRNA 主排序按验证 NDCG@10 选型；新药物保留验证 AUC 选型的主比较，另列验证 NDCG@30 的排序配置。阈值为 miRNA >10 阳性、药物 >30 阳性；所有相反类型候选及按 ID 的并列规则保持一致。全部有阳性实体的队列也单独保留。

论文正文、摘要、Dataset 段落、图表和排版保持不动，论文仓库 HEAD 为 `eca65c62d9cc763da8f96bc37942638e760f89fb`，核查见 `reports/bundle_audit.json`。
