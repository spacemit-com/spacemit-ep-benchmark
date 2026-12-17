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

`model_path`、`data_path` 和 `bundle_path` 相对 `MODELZOO_ROOT`。单个模型沿用
`<任务>/<模型族>/<精度>/`。同一模型的多个组件或需要独立管理的输入变体，可在精度前增加一层目录。

```text
speech/qwen3_asr_0.6b/
├── encoder_frontend/dynq/
│   ├── qwen3_asr_0.6b_encoder_frontend.dynq.onnx
│   └── test_case_0/ … test_case_4/
└── encoder_backend/dynq/
    ├── qwen3_asr_0.6b_encoder_backend.dynq.onnx
    └── test_case_0/ … test_case_4/

segmentation/mobilesam/
├── decoder_dynamic/fp16/
│   └── mobilesam_decoder_sim.fp16.onnx
└── decoder_points2/fp16/
    ├── mobilesam_decoder_sim.fp16.onnx
    └── test_case_0/ … test_case_1/
```

MobileSAM 的两个 ONNX 文件同名，输入的提示点数量不同。原始模型接受动态点数，仅作来源留存。
基准用例 `segmentation_mobilesam_decoder_points2_fp16` 使用固定两点版及其配套参考输出。

每个精度目录只放一个 ONNX。迁移目录时保留 `model_id` 和配置 `id`，
同步更新用例路径和两份 SHA-256 清单。路径参与用例摘要计算，已归档的跑分记录保留原有摘要。

## 运行模式（`backend`）命名约定

`results/<target>/<backend>/...` 与 `meta.json` 中的 `backend` 显式区分执行模式：

| `backend` | 含义 |
| --- | --- |
| `ort_default` | ONNX Runtime + SpacemiT EP Default 后端（`cases/` 中未显式写 `backend` 时默认值） |
| `epc_tile` | AOT EPC（TileCompiler 导出 bundle + `epc_model_runner` / `epc_test_runner`） |
| `epc_mlir` | AOT EPC（spine_mlir 导出 bundle） |

`ort_default` 性能用例可设置 `use_dataset_inputs: true`，由 `onnxruntime_perf_test` 读取
ONNX 同目录下 `test_case_N` 中的 TensorProto 输入。`input_shapes` 用于选择匹配的数据集。
Matcha 声学模型与 SenseVoice 使用各自的 `test_case_0` 计时。
Qwen3-ASR 前端由 ORT 从五个同形状的 log-Mel 样本中取输入，后端使用长度为 128 的 `test_case_1`。
四个模型的精度测试各使用五组 NPY 样本。
运行这些性能用例需要支持 `use_dataset_inputs` 的 `spacemit-ep/test/ci_test`。

`epc_tile` / `epc_mlir` 用例在 `cases/` 中通过 `bundle_path` 指定 modelzoo 中的预编译 bundle 相对路径（例如 `classification/resnet50/fp16/epc_model_k3_t4`）：
- modelzoo 已存在该 bundle 时，`skip: false`，`manifests/models.sha256.json` 记录其 `bundle_sha256` 并由 `validate.py` 校验存在性；
- modelzoo 暂缺该 bundle 时，`skip: true`（附 `skip_reason`）；当测试时显式启用或 `bundle_path` 目录不存在时，由 `test/ci_test` 通过 `--epc-cli` 从 `model_path` 现编现测。

`epc_mlir` 精度用例覆盖 ResNet18、ResNet50、MobileNetV2 和 EfficientNet-B0 的 FP32、FP16 变体，
以及 YOLOv5n FP16。K1 为一线程和四线程，K3 为四线程和八线程。K3 的 ViT-B/16 FP16 两档用例默认跳过，
因为 MLIR 参考流水线在 `test_case_4` 上的余弦相似度为 0.99875，低于 0.999。
这些用例运行时从 ONNX 现编。调用
`spacemit-ep/test/ci_test/ci_accuracy_test.py --backend epc_mlir` 时按板型传 `--target k1` 或 `--target k3`，并通过
`--epc-cli` 指定启用了 `--with-spine-mlir` 的 x86_64 编译工具。板端运行包需包含 `epc_test_runner`。

上述六个模型的 FP16 变体均有 `epc_mlir` 性能用例，K1 为一线程和四线程，K3 为四线程和八线程。使用
`spacemit-ep/test/ci_test/ci_perf_test.py --backend epc_mlir`，按板型传 `--target k1` 或 `--target k3`，提供同样的
`--epc-cli` 和包含 `epc_model_runner` 的板端运行包。每个配置预热 10 次，计时 5 次，
采集 1 轮。ViT-B/16 FP16 的性能用例独立启用，每轮超时在 K1 为 7200 秒，在 K3 为 2400 秒。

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

可使用 `--results-dir` 读取其他归档目录，或用 `--output` 指定目标 HTML 文件。

GitLab 会在 MR 流水线中校验归档、运行看板测试并生成 `public/index.html`，可从 `check-dashboard` 作业下载预览。合入默认分支后，`pages` 作业重新校验并发布最新归档。项目成员可从 **Deploy → Pages** 打开站点。
