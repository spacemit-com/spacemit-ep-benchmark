# spacemit-ep-benchmark

`spacemit-ep` 整模型测试用例、SHA-256 清单及性能与精度归档。

[在线跑分看板](https://spacemit-com.github.io/spacemit-ep-benchmark/) · [模型速查](cases/README.md) · [用例入口](cases/ci_test_spacemit_ort_cases.json) · [历史报告](reports/history.md)

## 目录结构

| 目录 | 内容 |
| --- | --- |
| [cases/](cases/) | 用例入口和数字分片 `ci_test_spacemit_ort_cases.<N>.json` |
| [manifests/](manifests/) | `cases.sha256.json` 记录用例配置摘要，`models.sha256.json` 记录 ONNX、golden 和 EPC bundle 摘要 |
| [results/](results/) | 按 `<target>/<backend>/<YYYYMMDD>_<ep_short_sha>/` 归档 `meta.json`、`perf.csv` 和可选的 `accuracy.csv` |
| [index/](index/) · [reports/](reports/) | 自动生成的提交索引、历史汇总和各平台最新报告 |
| [pages/](pages/) · [scripts/](scripts/) | 看板模板和维护脚本 |

## Modelzoo 模型目录

`model_path`、`data_path` 和 `bundle_path` 均相对 `MODELZOO_ROOT`。目录格式为 `<任务>/<模型族>/<精度>/`，多组件模型或输入变体可在精度前加一层目录。

- 每个精度目录只放一个 ONNX 文件，同目录存放 `test_case_N/` 样本和可选的 EPC bundle。
- 按 `model_id` 从 `cases/` 读取路径。迁移目录时保留 `model_id` 和配置 `id`，更新路径及两份清单。

## 运行模式

| `backend` | 执行方式 |
| --- | --- |
| `ort_default`（默认） | ONNX Runtime + SpacemiT EP Default |
| `epc_tile` | TileCompiler 导出的 AOT EPC bundle |
| `epc_mlir` | spine_mlir 导出的 AOT EPC bundle |

`ort_default` 精度用例读取 NPY 输入和参考输出。性能用例设置 `use_dataset_inputs: true` 后读取 `test_case_N/` 中的 TensorProto 输入，可用 `input_shapes` 匹配样本。

EPC 用例通过 `bundle_path` 指定预编译产物。按需编译时，更新清单可加 `--allow-missing-bundles`，运行 CI 时用 `--epc-cli` 指定编译工具。

## 常用命令

### 更新清单

```bash
# 仅修改用例参数
python3 scripts/update_manifests.py

# 新增模型或更新资产
python3 scripts/update_manifests.py --modelzoo-root "$MODELZOO_ROOT"
```

### 校验用例、清单和归档

```bash
python3 scripts/validate.py

# 额外检查模型目录、ONNX 文件大小和预编译 bundle 文件
python3 scripts/validate.py --modelzoo-root "$MODELZOO_ROOT"

# 重算 ONNX、golden 和预编译 bundle 的 SHA-256
python3 scripts/validate.py --modelzoo-root "$MODELZOO_ROOT" --verify-sha256
```

### 归档 CI 结果

运行 `spacemit-ep/test/ci_test` 时指定 `--cases <repo>/cases/ci_test_spacemit_ort_cases.json`。归档时按实测环境填写板卡和系统参数，无精度结果时省略 `--acc-results`。

```bash
python3 scripts/ingest_ci_run.py \
  --ep-commit "$EP_COMMIT" --ep-ref main \
  --target k3 --os linux --backend ort_default \
  --perf-results "$PERF_RESULTS" --acc-results "$ACC_RESULTS" \
  --board-host k3-dev-007 --board-model "SpacemiT K3 Pico ITX" \
  --os-distro "Bianbu 4.0.1 (Resolute Raccoon)" --kernel "6.18.3-generic" \
  --gp-clock-mhz 2400 --ai-clock-mhz 2000 \
  --artifact-ref "$ARTIFACT_REF"
```

归档时自动更新索引和报告。使用默认 `results/` 目录时还会生成 `public/index.html`。

### 对比性能

```bash
# 同一后端的两个提交
python3 scripts/compare_commits.py \
  --base "$OLD_SHA" --head "$NEW_SHA" --target k3 --backend ort_default

# 同一提交的两个后端
python3 scripts/compare_commits.py \
  --base "$EP_COMMIT" --head "$EP_COMMIT" \
  --target k3 --base-backend ort_default --head-backend epc_tile
```

### 生成离线看板

```bash
python3 scripts/build_pages.py
```

打开 `public/index.html` 查看结果。用 `--results-dir` 和 `--output` 分别指定归档目录和输出文件。

通过率的分母包含跳过的用例。缺少 `accuracy.csv` 时，精度显示为“未记录”。单用例趋势线仅连接相邻两次均成功、指标有效且模型、用例、bundle、线程和设备环境可比的测点。
