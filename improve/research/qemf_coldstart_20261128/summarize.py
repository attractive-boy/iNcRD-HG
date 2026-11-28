"""Generate the development report from audited, validation-locked results."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
KINDS = ("rna", "drug")
DATASETS = ("MiDrug", "MDR", "MDS")
NAMES = {"rna": "新 miRNA", "drug": "新药物"}
ROUNDS = (("profile", HERE, "QEMF-MDA profile"),
          ("neural", HERE / "neural_round", "QEMF-MDA neural"),
          ("final", HERE / "final_round", "QEMF-MDA-CS"))
ORIGINAL = "QEMF-MDA original"
COLDMASK = "QEMF-MDA drug-coldmask"
FINAL_AUC = "QEMF-MDA-CS (validation AUC)"
FINAL_RANKING = "QEMF-MDA-CS (ranking selection)"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def one(frame, kind, dataset, model):
    found = frame[(frame.kind == kind) & (frame.dataset == dataset) & (frame.model == model)]
    assert len(found) == 1, (kind, dataset, model, len(found))
    return found.iloc[0]


def pair(row):
    return "%.4f / %.4f" % (row.auc, row.ap)


def arrow(old, new):
    return "%.4f → %.4f" % (old, new)


def source_lock_audit(root):
    lock_path = root / "selection_lock.json"
    lock = json.loads(lock_path.read_text())
    assert digest(root / "protocol.json") == lock["protocol_sha256"]
    runner = {HERE: "run_experiments.py", HERE / "neural_round": "launch.py",
              HERE / "final_round": "run_final.py"}[root]
    assert digest(root / runner) == lock["runner_sha256"]
    for name, expected in lock["selections"].items():
        assert digest(root / "validation" / name) == expected
    if root == HERE:
        for name, expected in lock["implementation_sha256"].items():
            assert digest(HERE / name) == expected
    elif root.name == "neural_round":
        for name, expected in lock["code_sha256"].items():
            base = root if name == "neural_cold.py" else HERE
            assert digest(base / name) == expected
    else:
        assert digest(root / "final_fusion.py") == lock["code_sha256"]["final_fusion"]
        assert digest(HERE / "selection_lock.json") == lock["profile_lock_sha256"]
        assert digest(HERE / "neural_round/selection_lock.json") == lock["neural_lock_sha256"]
    snapshot = root / "provenance" / ("locked_round" if root == HERE else "locked")
    checked = 0
    for path in snapshot.rglob("*"):
        if path.is_file() and not path.name.endswith("_selection_search.json"):
            assert digest(path) == digest(root / path.relative_to(snapshot))
            checked += 1
    return dict(frozen_utc=lock["frozen_utc"], selections=len(lock["selections"]),
                lock_sha256=digest(lock_path), sources_and_selection_hashes_verified=True,
                identical_snapshot_files=checked)


def main():
    classification, ranking = [], []
    for name, root, prefix in ROUNDS:
        c = pd.read_csv(root / "reports/classification_summary.csv")
        r = pd.read_csv(root / "reports/ranking_summary.csv")
        models = c.model.str.startswith(prefix)
        if name == "profile":
            models |= c.model.isin([ORIGINAL, COLDMASK])
        classification.append(c[models & (c.selection == "auc") &
                                (c.scoring == "raw_logit")].assign(development_round=name))
        models = r.model.str.startswith(prefix)
        if name == "profile":
            models |= r.model.isin([ORIGINAL, COLDMASK])
        ranking.append(r[models].assign(development_round=name))
    cdev, rdev = pd.concat(classification, ignore_index=True), pd.concat(ranking, ignore_index=True)
    out = HERE / "reports"
    cdev.to_csv(out / "classification_development.csv", index=False, float_format="%.15g")
    rdev.to_csv(out / "ranking_development.csv", index=False, float_format="%.15g")
    final_c = pd.read_csv(HERE / "final_round/reports/classification_summary.csv")
    final_r = pd.read_csv(HERE / "final_round/reports/ranking_summary.csv")
    final_eligible = final_r[final_r.cohort == "eligible"]
    comparison = pd.read_csv(HERE / "final_round/reports/comparison_with_best_available.csv")
    chosen = pd.read_csv(HERE / "final_round/reports/selected_recipes.csv")
    protocol = json.loads((HERE / "protocol.json").read_text())
    gaps = []
    for split in protocol["splits"]:
        kind, dataset, fold = split["kind"], split["dataset"], split["fold"]
        assert digest(split["path"]) == split["sha256"]
        row = dict(kind=kind, dataset=dataset, fold=fold)
        with np.load(split["path"]) as data:
            side = 0 if kind == "rna" else 1
            for part in ("val", "test"):
                pairs, y = data[part + "_pairs"], data[part + "_y"]
                _, positives = np.unique(pairs[y == 1, side], return_counts=True)
                row[part + "_entities"] = len(np.unique(pairs[:, side]))
                row[part + "_eligible"] = int((positives > (10 if kind == "rna" else 30)).sum())
        sel = chosen[(chosen.kind == kind) & (chosen.dataset == dataset) &
                     (chosen.fold == fold) & (chosen.task == "classification")].iloc[0]
        test_path = HERE / "final_round/results" / ("%s_%s_f%d.json" % (kind, dataset, fold))
        test = json.loads(test_path.read_text())["rows"]["fusion_auc"]
        row.update(validation_auc=sel.validation_auc, test_auc=test["auc"],
                   validation_ap=sel.validation_ap, test_ap=test["ap"],
                   auc_validation_minus_test=sel.validation_auc - test["auc"])
        gaps.append(row)
    gap = pd.DataFrame(gaps)
    gap.to_csv(out / "validation_test_gap.csv", index=False, float_format="%.15g")

    manuscript = Path("/data1/licheng/incrd-hg/overleaf/MIRVET-latex")
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(manuscript), text=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(manuscript), text=True).strip()
    assert not status and head == protocol["manuscript_repo_commit"]
    audits = {name: source_lock_audit(root) for name, root, _ in ROUNDS}
    result_counts = {name: len(list((root / "results").glob("*.json"))) for name, root, _ in ROUNDS}
    assert all(n == 30 for n in result_counts.values())
    bundle = dict(rounds=audits, tested_folds=result_counts,
                  manuscript=dict(path=str(manuscript), head=head, clean=True,
                                  identical_to_experiment_start=True),
                  summary_script_sha256=digest(__file__),
                  result_aggregators={name: json.loads((root / "reports/audit.json").read_text())["aggregator_sha256"]
                                      for name, root, _ in ROUNDS},
                  interpretation="Exploratory historical folds; no test-selected recipe or confirmatory claim.")
    (out / "bundle_audit.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n")

    report = ["# QEMF-MDA 冷启动改进记录（2026-11-28）", "",
              "已完成 profile 迁移、实体掩蔽神经解码器和最终融合三轮实验，每轮覆盖两个冷启动方向、三个数据集和五折，共 90 个锁定后的测试任务。神经解码器共完成 90 次训练。最终开发版本暂称 QEMF-MDA-CS。",
              "",
              "本轮尚未达到‘三个数据集、两个方向、两组指标全部最佳’：新 miRNA 的分类 AUC/AP 在三个数据集上均超过现有可复核对照；新药物的 MiDrug、MDR 分类仍低于已有 drug-coldmask 版本，MDR 也低于原始 QEMF。新 miRNA 的 MDR 排序四项主指标均超过已收集对照，MDS 排序仍落后于 JMSSMMA。所有配置按验证集规则固定，未按测试结果从三个版本中挑选最高值。",
              "",
              "这些划分的历史测试结果此前已知，profile 结果也在后续开发前被观察过。因此这是探索性开发记录，不能作为独立确认‘最佳’或统计显著性的证据。论文仓库保持干净，HEAD 与实验开始时一致，正文、摘要、Dataset 段落和排版未修改。",
              "",
              "本轮实现了三个相互衔接的改动：", "",
              "1. 在固定 QEMF 预测上加入训练实体的关联谱迁移，结合分子属性核、整实体掩蔽 GNN 表示、候选侧平滑和 EASE 传播。",
              "2. 冻结原始 QEMF 编码器（新 miRNA）或已有 drug-coldmask 编码器（新药物），将训练实体分为五组；每次物理删除当前组的全部目标边及反向边，训练属性与上下文投影、双线性交互和属性生成的偏置。损失包括抽样 BCE 与全候选池困难负例排序项，未加入实体 ID 嵌入。",
              "3. 融合固定原模型、profile 和 neural 分支，搜索步长为 0.25 的非负权重组合。分类使用验证集 AUC；排序使用新 miRNA 的 NDCG@10、新药物的 NDCG@30。全局归一化参数只由验证预测确定；逐实体归一化不使用标签。",
              "",
              "目标关联图只使用训练阳性边，训练/验证/测试的目标实体互不重叠。冷实体仍具有原数据提供的属性和辅助图信息；本轮未增加外部特征。完整排序候选池包含所有相反类型实体，分数相同时按候选 ID 升序。排序评估的已知阳性数阈值与原流程相同：miRNA >10、药物 >30。", "",
              table(["数据集", "新 miRNA 排序实体数", "每个 miRNA 的候选药物数", "新药物排序实体数", "每个药物的候选 miRNA 数"],
                    [["MiDrug", 198, 216, 33, 605], ["MDR", 110, 105, 28, 1317], ["MDS", 106, 140, 27, 1252]]),
              "",
              "下表为分类五折均值，每格依次为 AUC / AP。原始版本和已有 coldmask 作为固定参考；三个开发版本均保留。逐折值与标准差见 [classification_development.csv](classification_development.csv) 和各轮 classification_per_fold.csv。", ""]
    class_rows = []
    delta_rows = []
    for kind in KINDS:
        for dataset in DATASETS:
            original = one(final_c, kind, dataset, ORIGINAL)
            coldmask = pair(one(final_c, kind, dataset, COLDMASK)) if kind == "drug" else "—"
            values = [one(cdev, kind, dataset, prefix + " (validation AUC)") for _, _, prefix in ROUNDS]
            class_rows.append([NAMES[kind], dataset, pair(original), coldmask] + [pair(v) for v in values])
            best = comparison[(comparison.kind == kind) & (comparison.dataset == dataset) &
                              (comparison.task == "classification")]
            a, p = best[best.metric == "auc"].iloc[0], best[best.metric == "ap"].iloc[0]
            delta_rows.append([NAMES[kind], dataset, a.best_comparator, "%+.6f" % a.delta,
                               p.best_comparator, "%+.6f" % p.delta, int(a.comparators)])
    report += [table(["方向", "数据集", "原始 QEMF", "已有 coldmask", "Profile", "Neural", "最终融合"], class_rows), "",
               "最终分类配置相对现有可复核 AUC 选型对照的差值如下。正值代表本轮均值更高；差值未进行显著性声明。", "",
               table(["方向", "数据集", "最强 AUC 对照", "ΔAUC", "最强 AP 对照", "ΔAP", "得分来源数"], delta_rows), "",
               "分类对照覆盖并不完整：MiDrug 的新 miRNA 有四个可用原始得分来源，新药物有两个；MDR/MDS 的新 miRNA 各有九个来源，新药物各有十二条来源。药物来源中档案 MIRVET 与重建原始 QEMF 有重合条目，来源数不等于独立方法数。概率归档对照另行保留，不进入原始得分的主比较。", "",
               "完整候选排序按冷实体宏平均。表中的 mAP 是各实体完整候选池 AP 的均值，与抽样分类 AP 不同。下面每格展示‘原始 QEMF → 最终融合’；新 miRNA 的主排序配置按验证 NDCG@10 选型，新药物的主比较保留论文采用的验证 AUC 选型。", ""]
    rank_rows = []
    baseline_rows = []
    for kind in KINDS:
        for dataset in DATASETS:
            k = 10 if kind == "rna" else 30
            old = one(final_eligible, kind, dataset, ORIGINAL)
            new = one(final_eligible, kind, dataset, FINAL_RANKING if kind == "rna" else FINAL_AUC)
            rank_rows.append([NAMES[kind], dataset, k,
                              arrow(old["precision%d" % k], new["precision%d" % k]),
                              arrow(old["ndcg%d" % k], new["ndcg%d" % k]),
                              arrow(old["recall%d" % k], new["recall%d" % k]), arrow(old.ap, new.ap)])
            if kind == "drug":
                b = one(final_eligible, kind, dataset, COLDMASK)
                s = one(final_eligible, kind, dataset, FINAL_RANKING)
                baseline_rows.append([dataset, "%.4f" % b.precision30, "%.4f" % b.ndcg30,
                                      "%.4f" % b.recall30, "%.4f" % b.ap,
                                      "%.4f" % s.precision30, "%.4f" % s.ndcg30,
                                      "%.4f" % s.recall30, "%.4f" % s.ap])
    report += [table(["方向", "数据集", "k", "P@k", "NDCG@k", "R@k", "mAP"], rank_rows), "",
               "排序对照中，MDR/MDS 新 miRNA 和三个数据集的新药物均有十个原生方法；MiDrug 新 miRNA 只有四个可用参考方法。另包含已冻结的 QEMF/coldmask 参考。MiDrug 新药物使用经过归档均值、33 个实体 ID、阳性数及候选数核对的逐实体 CSV；该归档未捆绑完整候选得分矩阵。", "",
               "最终新 miRNA 排序：MiDrug 的 P@10、NDCG@10、R@10 高于可用对照，但 mAP 低于原始 QEMF 0.001995；MDR 四项均高于已有对照；MDS 四项均低于 JMSSMMA。最终新药物 AUC 选型配置：MiDrug/MDR 只有 R@30 高于最强对照，其余三项仍落后；MDS 四项均落后。", "",
               "新药物另保留验证 NDCG@30 选型的排序配置。它与原生方法的 AUC 选型规则不同，单独列出，不能混入相同选型规则的主比较：", "",
               table(["数据集", "coldmask P@30", "coldmask NDCG@30", "coldmask R@30", "coldmask mAP",
                      "排序融合 P@30", "排序融合 NDCG@30", "排序融合 R@30", "排序融合 mAP"], baseline_rows), "",
               "该排序配置在 MiDrug/MDR 的 R@30 高于已收集对照，其 P@30、NDCG@30、mAP 仍未超过最强对照；MDS 四项也未超过。所有实体、两种阈值队列和 k=10/30 的完整结果见 [ranking_development.csv](ranking_development.csv)。与最强可用参考的每项差值见 [最终比较 CSV](../final_round/reports/comparison_with_best_available.csv)。", "",
               "药物方向存在明显的验证/测试差异。每折 MiDrug/MDR/MDS 的验证药物分别只有 26/13/17 个；满足 >30 阳性阈值的验证实体分别为 1–8、1–8、3–6 个。下表按固定分类配置统计，未据此修改配置：", ""]
    gap_rows = []
    for dataset in DATASETS:
        t = gap[(gap.kind == "drug") & (gap.dataset == dataset)]
        gap_rows.append([dataset, "%.4f" % t.validation_auc.mean(), "%.4f" % t.test_auc.mean(),
                         "%+.4f" % t.auc_validation_minus_test.mean()])
    report += [table(["新药物数据集", "验证 AUC 均值", "测试 AUC 均值", "验证减测试"], gap_rows), "",
               "这提示候选模型与超参数选型的稳定性需要进一步评估；当前结果无法单独确定差异的原因。下一轮应预先固定新的实体分组，在训练实体内采用多组伪冷启动验证，减少搜索自由度，并将分类和完整排序目标分别验证；药物侧还应检验分子属性是否提供了超出候选流行度的可迁移信息。当前 test 上的最高值不用于制定替代配方。逐折实体数及差值见 [validation_test_gap.csv](validation_test_gap.csv)。", "",
               "数值审计发现，历史 float32 sigmoid 概率存在饱和并列，可能损失排序精度。因此本轮分类主比较从完整候选原始得分重新计算。比如 MDR 药物 coldmask 的 AUC/AP，原始得分为 0.714920/0.706013，概率归档为 0.710659/0.694227；MDS 原始 QEMF 分别为 0.693316/0.693545 和 0.693263/0.691714。该修正仅记录在实验报告，论文分数未改写。完整审计见 [probability_saturation_summary.csv](probability_saturation_summary.csv)。", "",
               "135 组整实体掩蔽表示已与物理删边后的 GNN 输出核对，最大误差为 0.000106812，低于预设 0.0003；神经训练的 150 个掩蔽上下文均核验目标边度数为 0。三轮聚合器分别从保存的完整得分和原始标签重算分类及逐实体排序，核对了 280 个原生归档得分池与相应 SHA256。", "",
               "第一次 neural 聚合因同名模块被历史路径遮蔽，误导入旧实验的启动脚本；该脚本重写了 jobs.json 并生成 Python 缓存，177 个任务均已有结果，没有重新训练。原始权重、划分和结果文件未改动；重写后的任务清单已核对符合原启动脚本生成的内容，但事前未保存该清单哈希，不能声称做过清单的前后字节比较。聚合器已改为按文件路径导入本轮 launcher，复算通过。失败脚本、日志及影响核查见 [aggregation_attempt_01](../neural_round/provenance/aggregation_attempt_01/incident_audit.json)。", "",
               "三轮配置冻结时间（UTC）及结果：", "",
               table(["轮次", "选择冻结时间", "已锁配置数", "完成测试数"],
                     [[name, audits[name]["frozen_utc"], audits[name]["selections"], result_counts[name]]
                      for name, _, _ in ROUNDS]), "",
               "最终融合的 30 组配置在 neural 和 final 测试开始前全部固定；三轮原始代码、runner、protocol、选择文件与锁定快照的哈希均复核通过。核查记录见 [bundle_audit.json](bundle_audit.json)，每轮得分文件哈希见各轮 reports/audit.json。旧 pilot、初版聚合与失败材料都保留在 provenance 中。", "",
               "实现与复现入口：[profile_transfer.py](../profile_transfer.py)、[entity_masking.py](../entity_masking.py)、[neural_cold.py](../neural_round/neural_cold.py)、[final_fusion.py](../final_round/final_fusion.py)。最终选择文件位于 final_round/validation/*_selection.json，候选得分位于 final_round/results/*_scores.npz，其中 fusion_auc 对应分类配置，fusion_ranking 对应排序配置。权重、缓存、完整得分及搜索轨迹保留在本机，未加入 Git；被排除文件没有删除。运行方法与输入依赖见 [README](../README.md)。", ""]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(dict(report=str(out / "REPORT.md"), tested_folds=result_counts,
                          manuscript_clean=True), ensure_ascii=False))


if __name__ == "__main__":
    main()
