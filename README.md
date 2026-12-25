# 仓库级自主功能开发智能体

**2026 秋季启元人工智能大赛 · 智能体赛道 · 赛题一**  
兰州大学 · 兰得动手 · R11 中期源码

智能体接收一个代码仓库和一份功能需求，在独立副本上尝试修改，通过测试反馈选择候选，最终将选中的修改写回任务仓库。评审可从 [统一入口](run_agent.sh)、[任务分派](agent.py)、[Python 工作流](workflow.py) 和 [部署指南](deploy/HOWTO.md) 开始阅读。

## 从源码运行

仓库根目录就是运行目录。从 GitHub 克隆时跳过部署指南中的离线包解压步骤，使用下列源码构建路径。首次构建需要联网获取锁定的依赖和上游源码。模型权重、预编译快照、评测数据及本机日志均不随仓库分发。

在 Linux x86_64 环境中准备 Python 3.12、兼容 CUDA 12.8 的 PyTorch、CUDA 开发工具、CMake、make、gcc、g++、patch 和 readelf。以下配置面向同机两张 RTX 5090。先在仓库根目录校验文件并编译。

```bash
set -e
sha256sum --quiet -c SHA256SUMS
python3 deploy/preflight.py check --release
QY_CUDA_ARCH=120 QY_BUILD_JOBS=8 ./install.sh --build-core
```

将与 [模型清单](deploy/qwen38.lock.json) 一致的完整权重目录挂载到下方路径。在独立、无外网的任务环境中运行，按任务预装项目依赖。使用可丢弃的仓库副本，避免以管理员身份运行待测项目。

```bash
export QY_MODEL_PATH=/models/Qwen3.8-27B
python3 deploy/weights.py "$QY_MODEL_PATH" --source local
export CUDA_VISIBLE_DEVICES=0,1 QY_TP=2 QY_HOST=127.0.0.1 QY_PORT=8000
export QY_MODEL_ID=Qwen3.8-27B QY_CONTEXT=8192 QY_NEW_TOKENS=1536
export QY_ISOLATED=1 QY_THINKING=off
./start_model.sh > .cloud/model.log 2>&1 &
service_pid=$!
trap 'kill "$service_pid" 2>/dev/null || true' EXIT
.venv/bin/python deploy/probe.py --timeout 350
./run_agent.sh --repo-path /workspace/repo \
  --task-file /workspace/task.md --output-dir /workspace/output
```

任务文件采用 UTF-8。输出目录需为空且位于待修改仓库之外。评审可查看工作树、修改摘要 `changes.diff` 和逐行记录执行过程的 `agent.log`。退出码 0 表示已交付修改，功能正确性仍需独立测试。

## 设计与验证范围

- Python 路径结合符号检索、带行号编辑、行为检查和回退机制，重点检查新功能与原有接口能否同时保留。其他语言使用 [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) 2.4.6，通过本项目统一入口适配任务参数与输出。
- 推理使用 [InfiniLM](https://github.com/InfiniTensor/InfiniLM/tree/2c49ff037d5b8c4dc278847ea2cab9816d93eecd) C++ 后端和 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) BF16。引擎构建与适配见 [engine.py](deploy/engine.py)，依赖版本见 [运行环境清单](deploy/linux-py312.lock)。
- R11 已完成本地工程验证。中期阶段的指定模型双卡实验来自此前版本，R11 尚无指定模型复测成绩。源码完整性可以在没有 GPU 和模型权重的环境中单独检查。
