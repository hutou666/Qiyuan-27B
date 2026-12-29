# 仓库级自主功能开发智能体部署说明

兰得动手 · 兰州大学 · 2026 秋季启元人工智能大赛 · 智能体赛道赛题一

本版依据[赛题一正文](https://gxtctab8no8.feishu.cn/wiki/FyuWwTtz8iwE8CkszTQcV7KNnkf)与[官方 FAQ 第 18 问](https://gxtctab8no8.feishu.cn/docx/ZIMSd9kueoUJdzxfGKkcXwGrntb#DjpmdqNNZoK6tvxPoD5cV2uRnih)配置模型。历史实验使用不同模型，成绩单独保存。

本系统使用 InfiniLM 的 C++ 后端和指定的 Qwen3.5-27B BF16 权重。部署时只需准备一次环境和模型。后续每题由同一入口接收独立的代码仓库、UTF-8 任务描述和输出目录。

## 一、准备运行目录

此前联调的基础环境为 Linux x86_64、Ubuntu 24.04.1、Python 3.12.3、PyTorch `2.6.0a0+ecf3bae40a.nv25.01`、CUDA 12.8、C++11 ABI 1，驱动 610.43.02。同机两张 RTX 5090，各 32 GB。快照包含应用层编译产物及锁定依赖，基础镜像须提供匹配的 PyTorch、CUDA 运行库、Python venv 和 Bash。显存接近上限，两卡应无其他占用。单卡 32 GB 不足以载入此版本的全部权重。

在交付目录运行以下命令。`work` 应为空目录。打包文件已保留 Linux 执行位，请直接在 Linux 解包。

```bash
set -e
mkdir -p work/agent
tar -xzf agent.tar.gz -C work/agent
tar -xf 复现环境/assets.tar -C work
(cd work/assets && sha256sum --quiet -c SHA256SUMS)
cd work/agent
sha256sum --quiet -c SHA256SUMS
python3 deploy/preflight.py check --release
export QY_ASSETS="$(cd ../assets && pwd)"
export QY_OFFLINE=1
./install.sh
```

`install.sh` 检测到配套 `INDEX.json` 和 `SHA256SUMS` 时自动使用快照，也可用 `./install.sh --snapshot` 指定。它创建项目私有 `.venv`，复用基础环境的 PyTorch，核验 pip、NCCL、各依赖包和 InfiniLM wheel。成功标志为 `.cloud/install-mode.txt` 内容是 `snapshot`，`.cloud/runtime.json` 含有效版本与文件摘要，`.cloud/pip-check.txt` 报告依赖检查通过。原始运行时清单在 `assets/snapshot/runtime.json`。源包、wheel 来源和许可证索引见 `assets/INDEX.json`。

若基础环境不同，在新目录选择 `QY_CUDA_ARCH=120 QY_BUILD_JOBS=8 ./install.sh --build-core` 从源码编译。需要 nvcc、CMake、make、gcc、g++、patch 与 readelf，架构号按实际设备设置。不要混用之前生成的 `.cloud`、`.venv`。编译流程使用 `deploy/engine.lock.json` 中固定的上游源码和子模块，按 `deploy/engine.py` 选择原生 CUDA 注意力实现。非实测设备还需重新核验引擎对模型与硬件的支持。

## 二、准备指定模型

[Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9) 的固定版本为 `81a287ca484a5e71148f5beb7f367bb5286d70f9`。`deploy/qwen35.lock.json` 记录 11 个 safetensors 分片和 10 个配套文件的大小及 SHA-256。权重单独挂载或在构建阶段下载，运行时无需访问外网。

已有完整目录时，将 `QY_MODEL_PATH` 指向该目录。为匹配服务返回的模型名，目录最后一级使用 `Qwen3.5-27B`。下例中的绝对路径按评测机的挂载设置替换。

```bash
export QY_MODEL_PATH=/models/Qwen3.5-27B
python3 deploy/weights.py "$QY_MODEL_PATH" --source local
```

共享盘目录额外带说明文件或模板不同的情况下，可在独立的空目录建立只读源的文件视图。只复制已锁定的模板和分词器配置，其余文件按清单校验并链接到共享权重。整个运行期保留源挂载。

```bash
export QY_MODEL_PATH="$PWD/.cloud/weights/Qwen3.5-27B"
python3 deploy/weights.py "$QY_MODEL_PATH" \
    --mount /models/shared/Qwen3.5-27B --metadata-dir "$QY_ASSETS/metadata"
```

如无本地权重，可在允许联网的准备机上对空目录执行 `python3 deploy/weights.py "$QY_MODEL_PATH" --source huggingface`。也可将来源改成 `modelscope`。两种来源使用同一份校验清单。挂载、已有目录、网络下载三种方式任选一种。来源或摘要不符会终止启动。

## 三、启动服务与执行任务

启动服务和智能体时都要配置模型目录与端口。以下代码使用同一 Bash 环境，任务运行前已为进程提供独立、无个人凭据的可丢弃容器。`QY_ISOLATED=1` 声明这项条件已经满足，该变量本身不创建隔离。请限制任务进程的网络和挂载权限，模型仅通过指定的本地服务调用。任务需要的语言工具链、项目依赖和测试依赖由任务环境提供。

```bash
set -e
export CUDA_VISIBLE_DEVICES=0,1
export QY_TP=2 QY_PORT=8000 QY_HOST=127.0.0.1
export QY_MODEL_ID=Qwen3.5-27B
export QY_CONTEXT=8192 QY_NEW_TOKENS=1536 QY_THINKING=off
export QY_ISOLATED=1
./start_model.sh > .cloud/model.log 2>&1 &
service_pid=$!
trap 'kill "$service_pid" 2>/dev/null || true' EXIT
.venv/bin/python deploy/probe.py --timeout 350
./run_agent.sh \
  --repo-path /workspace/repo \
  --task-file /workspace/task.md \
  --output-dir /workspace/output
```

`start_model.sh` 为前台服务。上例后台启动后以进程号管理生命周期。批量评测时可在同一服务下多次调用 `run_agent.sh`，为每题提供干净的工作副本和独立输出目录。使用独立服务进程时，保留 `QY_MODEL_BASE_URL` 指向 InfiniLM 的 `/v1`，并将 `QY_TOKENIZER_PATH` 指向与服务同版的分词器目录。默认使用 `QY_MODEL_PATH` 做本地 Token 计量。`deploy/probe.py --compare-thinking` 附加检查默认模板与关闭思考的短请求。

## 四、参数、输出与故障定位

| 参数 | 默认或本次采用的值 | 作用 |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES`、`QY_TP` | `0,1`、`2` | 指定可见设备和张量并行度 |
| `QY_DTYPE`、`QY_WEIGHT_LOAD` | `bfloat16`、`sync` | 服务推理精度与加载方式 |
| `QY_PAGED`、`QY_BLOCK_SIZE`、`QY_PREFILL` | `1`、`256`、`512` | 分页缓存和分块预填充，前缀缓存默认关闭 |
| `QY_STRATEGY` | `auto` | Python 使用编号源码编辑，其他语言使用 mini-SWE-agent |
| `QY_DESIGN` | `auto` | Python 根据任务风险、已有示例和调用余量决定是否先设计反例。`0` 关闭，`1` 在至少有三次调用预算时启用 |
| `QY_MAX_STEPS` | Python 默认 5，通用分支默认 12 | 单任务模型调用上限，可按统一评测预算覆盖 |
| `QY_MAX_SECONDS`、`QY_READY_SECONDS` | `300`、`90` | 整题和服务发现的秒数上限 |
| `QY_REQUEST_TIMEOUT` | `120` | 单次请求超时，仍受剩余时间限制。开发评测为 170 秒 |
| `QY_TASK_PYTHON` | 运行 Agent 的解释器 | 任务专用 Python 可执行文件，可指向预装项目依赖的环境 |
| `QY_TEST_SUITE` | `auto` | 根据项目选择 pytest 或 unittest |
| `QY_PYTEST_PLUGINS` | 空 | 按任务环境列出所需插件，默认禁用自动发现 |

- 最终改动保留在 `--repo-path` 指定的仓库。输出目录与仓库应分开，使用空目录。`agent.log` 每行一条 JSON 事件，按同一 `run_id` 关联模型、检索、执行、验证、改动摘要与退出状态。`changes.diff` 可用于人工阅读，实际工作树是最终依据。
- Python 路径按 `edit.parent` 和 `edit.changes` 记录相对于原仓库的文件摘要。`probe` 记录检查来源与原版表现，`observation` 区分接口缺失、行为断言和兼容性观察。`test.assertion_lines` 对应插入计数标记后的检查脚本，重复执行同一表达式只计一次不同表达式。`decision.reason` 给出取舍依据，`changes.selected_attempt` 指向最终写回的候选。模型自拟的预期可能出错，仍须用独立验收判断功能是否完整。
- 题面含受支持的 Python 代码块时，按块保留调用与断言顺序。没有可用代码块时，最多提取三条明确的字面量示例，逐条在独立副本验证。`preservation` 仅在原始仓库通过该对照时启用，`lost_starter_behavior` 表示新方案破坏了原有行为。
- 当有两项相互印证的失败或修复停滞时，程序可对单个修改过的可见区间尝试一次局部精简。它检查移到条件之前的局部更新和出口分支，保留相同条件和退出语句。`reduction` 记录修改前后摘要、位置和移动行，`reduction_result` 记录重新运行的公开测试和反例结果。仅在公开测试通过、所有生效检查通过且任务或对照的行为断言从失败转为通过时才可保留。此类修改的 `edit.origin` 为 `verified_reduction`，`step` 为空，不另计模型调用。失败时保持原副本，按剩余预算决定是否再请求模型。
- 退出码 0 表示交付了改动，1 表示没有可交付补丁、未完成或预算耗尽，2 表示参数、环境或程序异常。`Candidate` 表示仅保留了候选。`HypothesisChecked` 表示自拟例子或对照能区分改动前后。`LocallyChecked` 表示有题面样例参与且本地检查通过。各状态仍需独立验收。
- 遇到模型启动失败，先核对 `.cloud/model.log` 中的 28 文件校验、卡数和空闲显存。确认私有 NCCL 2.27.5 被加载。若出现 Token 计量冲突，核对挂载路径、`chat_template.jinja`、`tokenizer_config.json` 和思考模式。
- 旧测试无法收集时，检查 `agent.log` 的 `test_suite`、`test` 与 `baseline`。测试进程没有自动安装依赖的权限。大项目按相关模块选择旧测，未收集的项目不计为通过。unittest 额外发现子包和后缀为 `_test.py` 的模块，日志保留原有跳过项和收集异常。
- `read` 是读取请求。`retrieval.ranges` 是准备发送的行号。触发分词裁剪时，以同轮 `fitted_view.ranges` 为准。`relocate` 只预告重新定位，须有新的模型输出才可编辑。`alternative` 表示从起始副本重试，已保留的版本仍可回退。
- `entry_points` 与 `contract_observation` 分别记录按题面提取的入口和隔离副本中的调用结果。`contract_result` 区分实测冲突、已核对的条件、建议与未知项。使用公开调用输入比较默认行为时只采纳可重复的差异。没有合适的输入、环境或可对比返回值时不能推断该要求已经满足。
- `deploy/Dockerfile.offline` 提供离线应用层的镜像构建方式。在干净的 `work` 目录，用 `docker build --network=none -f agent/deploy/Dockerfile.offline --build-arg QY_BASE_IMAGE="$QY_BASE_IMAGE" -t qiyuan-agent:offline .` 构建。请先将指定基础镜像的完整标识设为 `QY_BASE_IMAGE` 并保证本地已有镜像。另附 `deploy/Dockerfile` 供用源码编译的环境选择。实测恢复使用 Linux 应用层快照。Docker 构建未实测。

## 五、开源组件与改动

- [InfiniLM](https://github.com/InfiniTensor/InfiniLM/tree/2c49ff037d5b8c4dc278847ea2cab9816d93eecd) 的版本标识为 0.1.0，源码固定在 `2c49ff037d5b8c4dc278847ea2cab9816d93eecd`。`deploy/engine.lock.json` 同时记录 InfiniCore、InfiniOps、InfiniRT、InfiniCCL 等子模块提交。部署脚本选择已有 CUDA 算子实现、绑定 NCCL、构建扩展并检查装载结果。模型服务保留上游接口。快照中保留上游项目的许可声明和随附文件。
- [mini-SWE-agent 2.4.6](https://github.com/SWE-agent/mini-swe-agent/tree/v2.4.6) 用于通用语言分支。使用原版 wheel，`general.py` 接入同一 InfiniLM 接口、计量、超时与命令记录，`source_changes.py` 管理临时工作区和最终改动。Python 主流程由本队实现。
- Transformers 5.8.1 用于分词和对话模板，pytest 8.4.2 与 unittest 用于测试。`deploy/linux-py312.lock` 固定应用依赖版本，`deploy/wheels-py312.txt`、`deploy/nccl-cu12.txt` 和 `deploy/installer.txt` 固定安装包摘要。权重不随源码包分发，使用时遵守原发布方的许可。
