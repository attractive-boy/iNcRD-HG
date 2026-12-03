# 2026 方法补读与冷启动协议核查（2026-12-03）

三个数据集全面最佳的目标尚未实现。已核验的 CS19 结果为 11/72 项主要比较达到当前声明比较集的最高点估计；这不代表统计显著性或优于所有已发表方法。当前条件四配对实验继续由原控制器执行，不修改其模型、标签锁、训练配方或选择门槛。

本次使用 nature-academic-search 多源检索及 nature-downloader 的开放获取路径。PubMed、Crossref、arXiv 的连通性预检均通过；实际发现检索使用 Crossref 和 Europe PMC，分别返回 15、50 条记录，后者总命中数为 247。记录包含重复、不相关文献及预印本版本，不能计作 65 篇精读。两篇主文通过合法的 PMC BioC / Europe PMC JATS 获取，精确 DOI 的 Crossref 元数据与主文标识匹配。MulDR 的 BioC 请求返回 HTTP 429；其方法已在此前归档读过，本次不重试、不计新阅读。未下载 PDF、补充文件、作者数据或模型权重。

## MPHGNN：方法先例与本地独立测试的标签路径

Huang 等，*MPHGNN: metapath-guided heterogeneous graph neural network for miRNA-drug resistance association prediction*，Briefings in Bioinformatics，2026-01-29，DOI [10.1093/bib/bbag013](https://doi.org/10.1093/bib/bbag013)，PMID 41608986，PMC12853127。

此次补读 Materials and method 的各小节、公式 (1)–(21) 和主表 1。BioC 的文本缺少数学表达，随后取得完整 JATS，并保存原始 LaTeX 公式于 `MPHGNN_equations.json`。这是方法与主表阅读，不是全文所有结果、图像或作者实验的复现。

主文使用 ncRNADrug、DrugBank、ENCORI、HumanNet、CCLE 和 PubChem，保留 7540 条 miRNA–drug 关联、579 条 drug–gene、827 条 miRNA–gene 和 5069 条 gene–gene 关系。其训练/验证五折采用平衡的关联样本，独立测试正负比例为 1:2；所读主方法没有给出当前任务所需的整 miRNA / 整 drug 零标签留出协议。表 1 的 AUC 0.9780 和 AUPR 0.9370 属于作者该协议，不能填入本项目的冷启动比较表。

公式 (8)–(14) 已明确使用 miRNA–gene–gene–drug 路径、双向聚合及注意力；公式 (15)–(18) 给出全局 GCN、边解码器及两支路平均。因此基因桥接、局部与全局融合本身已有直接先例，不能凭组件名称认定新颖性。

本机已有的 `new5_repro_20260919/repos/mphgnn_official/` 是历史下载快照。本次只读核对它的部分代码路径，没有导入或执行模块，也没有重新下载源码。该快照与论文实际实验版本的完整一致性未建立。

| 路径 | 源码证据 | 可以成立的判断 |
| --- | --- | --- |
| 独立测试图 | `load_data.py` 的 `load_test_data` 读取同一 `edge_label_index` 和 `edge_label`，用 `label == 1` 选取 `positive_edges`，把这些边及反向边加入 `graph_data`。该函数随后把相同正例和负例组装为被评估的 `data/label`，并一同返回。 | 被评估正例标签决定推理图中的目标关系；该路径不满足测试标签隔离。无需读取数据值或运行网络，即可确认这里的来源关系。 |
| 图被用于评分 | `main.py` 将返回的 `g_test` 传给 `val`；`val` 调用 `model(g, feature, x_val)`。`model.py` 的 `graph_embedding` 读取此图，`layer.py` 的 `Node_Embedding` 使用 `HeteroGraphConv`。 | 这不是只为计算指标创建的未使用图；正例标签参与了图编码的输入。 |
| 另一条全局分支 | `model.py` 又从当前 `mp_ins` 提取被查询的端点，作为全局 GCN 的边，随后评分；偏移固定为 605。 | 此分支依赖候选批次，直接移植到不同实体目录还存在固定偏移问题。这里的边来自全部被查询对，不单独证明它使用了正负标签，应与上一条标签路径区别分析。 |

历史台账的 0.9743–0.9755 AUC 是原实现的数值复现记录。独立测试图的标签路径使这些数字不能作为无泄漏性能证据，更不能证明同协议冷启动最佳。保留原数字、源码和日志，并在原台账旁补充这一审核结果。该发现只涉及已审读的本地快照，不据此推断论文所有实验；当前 CS19 声明比较集没有 MPHGNN，故不删除任何现有对手，也不改变 11/72 的比较口径。

后续若加入 MPHGNN 同协议基线，需要单独保存修改版，推理图只来自训练关联、删除冷实体的全部目标与反向边、绑定实际节点数，并先核验候选批次对预测的影响。原标签图上训练出的结果不能只换一张推理图就宣称已完成无泄漏重训。

## Drug-GCPR：条件冗余校正的实际作用

Zhu 等，*Drug-GCPR: Drug-Side Global Conditional Prior Residualization and Validation-Gated Reliability Modeling for Multimodal Drug–Target Affinity Prediction*，Bioengineering，2026-11-17，DOI [10.3390/bioengineering13111370](https://doi.org/10.3390/bioengineering13111370)，PMID 43088093，PMC13800115。

本次重点读 §2.1.3、§2.2.1–2.2.3、§2.5.3、§2.6.4、§3.4，核对公式 (17)–(23)、主表 4、主表 8 与讨论中的限制。完整 JATS 中保留原 MathML；没有执行作者模型、复算原始样本或读取独立补充文件。本文没有在此前本机 Markdown / BibTeX 阅读记录中检出；这只是本地阅读去重，不是穷尽检索。

其关键操作是从冻结图表征预测药效团潜变量：`p_hat = f_d(stop_gradient(h_d))`，再令 `p_star = p - alpha * p_hat`。`alpha` 为每个运行共享的单个标量，起点为 0、上界为 0.5；原头和图编码器不重训。分组内层选择之后，正式验证集再决定是否保留校正。正文明确说该操作不强制正交，也可能改变预测头的输入分布。它不是为每个药物–靶标对单独学习的条件系数。

冷启动结果对比的是 Selected 与 Plain Residual，而不是只与较弱的外部基线比较。Davis 的 cold-drug、cold-target 差值区间均跨零；KIBA cold-drug 的 MSE 从 0.363044 到 0.357588，差值区间为 [−0.011232, −0.001073]；KIBA cold-target 区间上端为零，排序相关指标也未同步提高。这些是作者报告及正文表格核对结果，不是本次重算。

该文支持保留未校正父模型、匹配直接消融、分组选择与实体相关的不确定性评估；它不证明潜变量相减必然改善本项目的 AUC/AP 或完整候选排序。其 Davis/KIBA 连续亲和力任务、药效团和 ESM-2 特征也不能直接作为 MiDrug/MDR/MDS 的结果。另需注意：精确实体隔离不等于骨架隔离，作者报告 KIBA 冷药物的非空骨架仍有 52.67–58.21% 与开发集重叠。

## 对当前实验的影响

继续完成已冻结的 96 次条件四配对拟合及其唯一数值/预测审计，再按原规则解锁验证比较。`s11 - s12 - s21 + s22` 消去可加行列偏移；这与 Drug-GCPR 的潜变量校正不同，不能把前者称为完整冗余消除或因果效应。

这两篇阅读没有建立新的性能增益，也没有理由重开失败家族或修改正在运行的辅助权重。若当前局部贡献门槛通过，仍须完成更广协议和折、三种子、60 个外层任务与 72 项主比较，并以锁定预测的配对结果评估增益稳定性。当前历史与重新分组结果属于探索性证据。

本次新增证据是：MPHGNN 的完整方法公式与本地独立测试标签路径、Drug-GCPR 的校正/选择粒度和冷启动增益边界。原科学拟合继续运行；没有启动重复训练、额外神经审计或访问新测试预测数组。`observe_progress.py` 可再次只读核验现有进程身份及已完成拟合收据。
