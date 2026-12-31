# xueshu_dajia · ML 论文诚信筛查 skill

给 Claude Code 用的 skill，检查机器学习论文的**数字、arXiv 版本、代码、研究做法**四个面，输出中文报告。

结果是需要作者解释的线索，不是学术不端认定。每条发现都要给出位置、证据和良性解释。

## 安装

```bash
git clone https://github.com/Rin-Li/xueshu_dajia
cp -R xueshu_dajia/ml-paper-integrity-audit ~/.claude/skills/
```

需要 Python 3.10+（除 `rng_figure_check.py` 需要 `numpy`、`pymupdf` 外，只用标准库）、`git`，以及 `pdftotext`（macOS：`brew install poppler`）。

然后在 Claude Code 里说：`检查这篇论文有没有问题：<PDF 路径或 arXiv ID>`

## 检查内容

| 脚本 | 查什么 |
|---|---|
| `claims_check.py` | 准确率颗粒度（GRIM / GRIMMER）、同一结果前后不一致、差值算错、不可能的标准差、差异是否大于噪声、补零假精度 |
| `formula_check.py` | 重算 p 值、相关系数区间、McNemar、平均列、加粗最优、倍数和百分比、子集关系、训练算力、参数量 |
| `rng_figure_check.py` | 图里的曲线、散点是不是用常见种子生成的随机数（只查矢量图） |
| `baseline_check.py` | baseline 数字和原论文是否一致，改动是否都对自己有利 |
| `arxiv_versions.py` | 各版本之间改了哪些数字 |
| `repo_scan.py` | 测试集泄漏、按标准答案计分、丢弃出错样本、写死结果、挑 seed、可疑或恶意代码、git 时间线 |
| `leakage_check.py` | 训练集和测试集的重复与近似重复、分组泄漏、测试题混入 prompt |
| `config_dump.py` | 论文超参数表和代码逐项对照 |
| `paper_prep.py` `find_repo.py` `xlsx_rows.py` | 提取论文文本、找代码仓库、读 Excel |

论文仓库只做静态阅读，默认不运行其中的代码。

## 在已知案例上的效果

| 案例 | 公开记录的问题 | 结果 |
|---|---|---|
| gzip + kNN 文本分类（ACL Findings 2023） | 平票时任一标签对就算对，准确率偏高 | 检出 |
| 同上，KirundiNews | 测试集 90.4% 与训练集重复 | 检出 |
| 同上，DengueFilipino | 数据加载脚本把 test 指到 train | 只看数据文件查不出，需要核对加载脚本 |
| Agent-Reflex（ICLR 2027，已撤稿） | 训练曲线是随机数 | 检出 |
| Informer（AAAI 2021） | 测试集丢弃最后一个 batch | 检出 |
| iTransformer（ICLR 2024） | 无（测试 batch 为 1，不受影响） | 有线索，需人工排除 |
| FITS（修复后） | 无 | 无误报 |

`gzip` 和 Agent-Reflex 的检测规则是看过案例后补上的，所以这张表是回归测试，不是独立的准确率评估。来源和细节见 [known_cases.md](ml-paper-integrity-audit/references/known_cases.md)。

## 局限

- 正则和语法树命中只是线索，必须读代码确认。
- 需要运行才能暴露的错误查不到。没有发现问题不等于结果已被验证。
- 不做生物医学图片取证。

## 测试

```bash
python3 ml-paper-integrity-audit/tests/test_skill.py
```

第三方代码声明见 [THIRD_PARTY_NOTICES.md](ml-paper-integrity-audit/THIRD_PARTY_NOTICES.md)。
