# 最小 AutoFlow 项目

整个目录可以复制到任意位置，无需阴阳师应用、模拟器、模型或图像库。需要 Python 3.11+。请只运行可信脚本，回放会执行本地 Python 代码。

## 从 SDK 仓库根目录试跑（PowerShell）

```powershell
py -3.12 -m venv .venv-demo
$python = (Resolve-Path .\.venv-demo\Scripts\python.exe).Path
& $python -m pip install .
$project = (Resolve-Path .\examples\minimal-project).Path
& $python -I -m autoflow --root $project list-scripts
& $python -I -m autoflow --root $project check hello.py
& $python -I -m autoflow --root $project replay hello.py --frames frames.json
& $python -I "$project\verify.py"
```

已有独立安装的 SDK 时，直接使用该环境的 Python，从设置 `$project` 开始即可。首次安装可能需要下载构建工具；下面的脚本检查和回放不联网。

## 验证与修改

- `scripts/hello.py` 是公开任务，`run` 的 `name` 和 `count` 是可配置参数。任务只检查取消状态和记录消息，不向设备发送输入。
- `scripts/_messages.py` 是项目私有辅助模块，不应列入任务目录。修改 `greeting` 可改变消息；同时更新验证脚本的期望值。
- `verify.py` 以脚本所在目录为项目根，调用 `read_script` 加载任务和辅助模块，通过 `Replay` 在模拟帧上运行，并检查返回值。成功时输出两行：

```text
Hello, Studio! #1
Hello, Studio! #2
```

创建自己的项目时，复制本目录，将 `$project` 改为副本的绝对路径。新增任务放入 `scripts/`，通用类型直接从 `autoflow` 导入，不要复制 SDK 源码。这个示例不含真实设备配置。
