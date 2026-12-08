# spacemit-ep-benchmark

`spacemit-ep` 整模型测试集合（cases）、模型/用例 SHA-256 锁定清单以及按 commit 归档的性能/精度基准仓库。

## 目录结构

```text
spacemit-ep-benchmark/
├── cases/                                  # 统一测试用例定义（直接兼容 spacemit-ep/test/ci_test）
│   ├── ci_test_spacemit_ort_cases.json     # 入口文件（schema_version: 1）
│   └── ci_test_spacemit_ort_cases.<N>.json # 数字分片（0 ~ 7，同模型下按 backend 区分 ort_default / epc_tile）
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
└── scripts/                                # 零外部依赖的 Python 维护脚本
    ├── common.py                           # 公共校验与 SHA-256 计算（与 ci_test 保持一致）
    ├── update_manifests.py                 # 刷新 manifests/cases.sha256.json 与 models.sha256.json
    ├── validate.py                         # 校验 cases schema、manifest 一致性及 modelzoo 资产
    ├── ingest_ci_run.py                    # 将 ci_perf_test / ci_accuracy_test 产物归档入库
    ├── build_reports.py                    # 重建 index/commits.jsonl 与 reports/*.md
    └── compare_commits.py                  # 对比两个 commit 或两个 backend 的性能差异
```

## 运行模式（`backend`）命名约定

`results/<target>/<backend>/...` 与 `meta.json` 中的 `backend` 显式区分执行模式：

| `backend` | 含义 |
| --- | --- |
| `ort_default` | ONNX Runtime + SpacemiT EP Default 后端（`cases/` 中未显式写 `backend` 时默认值） |
| `epc_tile` | AOT EPC（TileCompiler 导出 bundle + `epc_model_runner` / `epc_test_runner`） |
| `epc_mlir` | AOT EPC（spine_mlir 导出 bundle） |

`epc_tile` / `epc_mlir` 用例在 `cases/` 中通过 `bundle_path` 指定 modelzoo 中的预编译 bundle 相对路径（例如 `classification/resnet50/fp16/epc_model_k3_t4`）：
- modelzoo 已存在该 bundle 时，`skip: false`，`manifests/models.sha256.json` 记录其 `bundle_sha256` 并由 `validate.py` 校验存在性；
- modelzoo 暂缺该 bundle 时，`skip: true`（附 `skip_reason`）；当测试时显式启用或 `bundle_path` 目录不存在时，由 `test/ci_test` 通过 `--epc-cli` 从 `model_path` 现编现测。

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

入库会自动刷新 `index/commits.jsonl` 与 `reports/` 下的 Markdown 报告。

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
