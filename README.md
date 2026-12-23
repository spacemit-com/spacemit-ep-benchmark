# spacemit-ep-benchmark

`spacemit-ep` 整模型测试集合（cases）、模型/用例 SHA-256 锁定清单以及按 commit 归档的性能/精度基准仓库。

[在线跑分看板](https://spacemit-com.github.io/spacemit-ep-benchmark/)展示各平台和后端的最新跑分、历史趋势和用例明细。

[模型速查](cases/README.md)按任务列出模型来源、输入输出、参数量和单次前向计算量。同一模型的不同精度共用一个条目。

## 目录结构

```text
spacemit-ep-benchmark/
├── cases/                                  # 统一测试用例定义（直接兼容 spacemit-ep/test/ci_test）
│   ├── README.md                            # 模型速查与计算量统计口径
│   ├── ci_test_spacemit_ort_cases.json     # 入口文件（schema_version: 1）
│   └── ci_test_spacemit_ort_cases.<N>.json # 数字分片（0 ~ 8，同一模型下用 backend 区分执行模式）
├── manifests/                              # SHA-256 锁定清单（配置 + 资产分离）
│   ├── cases.sha256.json                   # 整套 cases_sha256、分片与逐 case 配置摘要
│   └── models.sha256.json                  # 逐 model_id 对应的 ONNX、golden 与预编译 EPC bundle 摘要
├── results/                                # 按 target / backend / commit 只追加的性能归档
│   └── <target>/<backend>/<YYYYMMDD>_<ep_short_sha>/
│       ├── meta.json                       # EP commit、依赖版本、板卡频率、backend、SHA256 校验值
│       ├── perf.csv                        # 逐 case 性能指标与对应 case/onnx SHA256
│       └── accuracy.csv                    # 可选：同 commit 对应精度门禁结果
├── index/
│   └── commits.jsonl                       # 自动生成的全局 commit 跑分索引
├── reports/
│   ├── history.md                          # 自动生成的跨 commit 汇总表
│   └── latest_<target>_<backend>.md        # 自动生成的最新性能表及相对上一基线的变化
├── pages/                                  # 本地与 GitLab Pages 共用的看板模板
└── scripts/                                # 零外部依赖的 Python 维护脚本
    ├── common.py                           # 公共校验与 SHA-256 计算（与 ci_test 保持一致）
    ├── update_manifests.py                 # 刷新 manifests/cases.sha256.json 与 models.sha256.json
    ├── validate.py                         # 校验 cases schema、manifest 一致性及 modelzoo 资产
    ├── ingest_ci_run.py                    # 将 ci_perf_test / ci_accuracy_test 产物归档入库
    ├── build_reports.py                    # 重建 index/commits.jsonl 与 reports/*.md
    ├── build_pages.py                      # 从 results/ 生成可离线打开的单文件 HTML 看板
    └── compare_commits.py                  # 对比两个 commit 或两个 backend 的性能差异
```

## Modelzoo 模型目录

`model_path`、`data_path` 和 `bundle_path` 均相对 `MODELZOO_ROOT`，按 `<任务>/<模型族>/<精度>/` 组织；多组件或独立输入变体可在精度前增加一层目录（`<任务>/<模型族>/<组件或变体>/<精度>/`）。

- 每个精度目录只放一个 ONNX 文件，同目录存放 `test_case_N/` 样本与可选预编译 EPC bundle。
- 按 `model_id` 从 `cases/` 读取路径，不要由目录名反推或拼接 ID。
- 调整目录时保留 `model_id` 和配置 `id`，同步更新用例路径及两份 SHA-256 清单。各任务模型目录见 [模型速查](cases/README.md)。

## 运行模式（`backend`）命名约定

`results/<target>/<backend>/...` 与 `meta.json` 中的 `backend` 显式区分执行模式：

| `backend` | 含义 |
| --- | --- |
| `ort_default` | ONNX Runtime + SpacemiT EP Default 后端（`cases/` 中未显式写 `backend` 时默认值） |
| `epc_tile` | AOT EPC（TileCompiler 导出 bundle + `epc_model_runner` / `epc_test_runner`） |
| `epc_mlir` | AOT EPC（spine_mlir 导出 bundle） |

- **`ort_default` 真实输入**：性能用例可设置 `use_dataset_inputs: true`，由 `onnxruntime_perf_test` 读取 ONNX 同目录下 `test_case_N/` 中的 TensorProto 输入，并通过 `input_shapes` 匹配对应样本；精度用例读取同目录下的 NPY 输入与参考输出。
- **`epc_tile` / `epc_mlir`**：通过 `bundle_path` 指定 modelzoo 中的预编译 bundle 相对路径；已存在时记录 `bundle_sha256` 并由 `validate.py` 校验，暂缺或需现编时由 `spacemit-ep/test/ci_test` 通过 `--epc-cli` 从 `model_path` 按目标板型实时编译运行。

## 常用命令

### 1. 修改用例后更新 SHA-256 清单

仅修改 `cases/` 参数时：
```bash
python3 scripts/update_manifests.py
```

新增模型或核对 NFS `MODELZOO_ROOT` 中真实模型与 golden 数据时：
```bash
python3 scripts/update_manifests.py --modelzoo-root "$MODELZOO_ROOT"
```

### 2. 校验配置、清单与模型资产

```bash
# 校验 cases schema、manifests 一致性及已归档 results 格式
python3 scripts/validate.py

# 额外核对 MODELZOO_ROOT 中每个 ONNX 文件与目录是否存在且大小匹配
python3 scripts/validate.py --modelzoo-root "$MODELZOO_ROOT"

# 全量重算 ONNX 与 golden SHA-256（较慢，用于发版前或资产审计）
python3 scripts/validate.py --modelzoo-root "$MODELZOO_ROOT" --verify-sha256
```

### 3. 将 CI 跑分结果按 EP commit 归档入库

运行 `spacemit-ep/test/ci_test/ci_perf_test.py` 时直接指定本仓库入口文件 `--cases <repo>/cases/ci_test_spacemit_ort_cases.json`，完成后执行入库：

```bash
python3 scripts/ingest_ci_run.py \
  --ep-commit <spacemit_ep_git_sha> \
  --ep-ref master \
  --target k3 \
  --os linux \
  --backend ort_default \
  --perf-results <ci_perf_output_dir> \
  --acc-results <ci_acc_output_dir> \
  --board-host k3-dev-007 \
  --board-model "SpacemiT K3 Pico ITX" \
  --os-distro "Bianbu 4.0.1 (Resolute Raccoon)" \
  --kernel "6.18.3-generic" \
  --gp-clock-mhz 2400 \
  --ai-clock-mhz 2000 \
  --artifact-ref <pipeline_url_or_nfs_path>
```

入库会自动刷新 `index/commits.jsonl` 与 `reports/` 下的 Markdown 报告。使用仓库默认的 `results/` 归档时，同时更新本地看板 `public/index.html`。

### 4. 对比两个 commit（或两个 backend）的性能差异

```bash
# 同平台同后端对比两个 commit
python3 scripts/compare_commits.py \
  --base <old_sha> --head <new_sha> \
  --target k3 --backend ort_default

# 同 commit 对比不同后端
python3 scripts/compare_commits.py \
  --base <sha> --head <sha> \
  --target k3 --base-backend ort_default --head-backend epc_tile
```

对比表会自动标注模型或用例定义发生变更的项（`MODEL CHANGED` / `CASE CHANGED`）以及精度失败项（`ACC FAIL`）。

### 5. 打开最新跑分和历史趋势看板

在仓库根目录运行以下命令，然后用浏览器直接打开 `public/index.html`。页面内嵌了数据、样式和脚本，可离线查看，也可以作为 GitLab Pages 的静态产物。默认入库流程会更新此文件。拉取其他人提交的新结果后，重新运行生成命令即可更新本地副本。

```bash
python3 scripts/build_pages.py
```

- 首页按平台、后端和操作系统分别取时间最新的一次跑分，总结合计性能与精度状态，并列出可比用例中最大的 P50 上升和下降。通过率以对应 CSV 的全部用例为分母，包含跳过项。精度统计来自各运行的 `accuracy.csv`，缺失时显示“未记录”。
- 历史趋势可切换分组通过率或单个配置的 P50、平均、P90、P95、吞吐量和工作集内存。横轴按跑分时间（UTC）先后等距排列，每个点对应一次归档。单用例曲线仅连接相邻两次都成功、指标有效、用例及模型摘要已知，且模型、用例、Bundle、线程配置、已记录的板型、系统和频率一致的测点。缺失的指标留空。
- 在用例明细中选择历史归档、切换性能或精度、按模型与状态筛选。性能行的“模型精度”沿用入库时的模型级结果。精度页展示独立的精度用例和诊断信息。
- 页面支持 URL 参数直达与精简嵌入模式：可用 `?group=k3/ort_default`（或 `k3/epc_tile`、`k1/ort_default`、`k3-x100/ort_default`）、`q=<关键词>`、`suite=performance|accuracy`、`status=PASS`、`metric=p50_latency_ms` 与 `#records` / `#trends` 锚点组合直达对应筛选视图；附加 `embed=1`（可选 `section=records|trends|overview`）可隐藏顶栏用于文档页 `<iframe>` 嵌入。

可使用 `--results-dir` 读取其他归档目录，或用 `--output` 指定目标 HTML 文件。

GitLab 会在 MR 流水线中校验归档、运行看板测试并生成 `public/index.html`，可从 `check-dashboard` 作业下载预览。合入默认分支后，`pages` 作业重新校验并发布最新归档。项目成员可从 **Deploy → Pages** 打开站点。

GitHub 镜像的流水线定义在 `.github/workflows/ci.yml`，步骤与 GitLab 相同：`check` 作业在每次 push 和 PR 上校验归档、跑看板测试、生成 `public/index.html` 并作为 `benchmark-dashboard` artifact 上传；`pages` 作业在推送到 `main` 后把同一份页面发布到 GitHub Pages（需要仓库设置 `PAGES_ENABLED` 变量为 `true` 并开启 Pages，私有仓库需相应套餐）。
