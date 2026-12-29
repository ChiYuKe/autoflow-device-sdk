# AutoFlow Device SDK

独立的设备自动化 SDK，需要 Python 3.11 或更高版本。

## 多开时如何处理实例报错

```python
from autoflow import Game, multi_instance

@multi_instance(independent=True)
def run(game: Game):
    game.check()
```

独立任务使用 `independent=True`，只停止报错的实例，等其他实例完成后汇总失败记录。组队任务使用 `independent=False`，一个实例报错会停止同组其他实例。省略装饰器时默认联动停止。

调度器在启动前读取入口函数的装饰器，参数必须直接写 `True` 或 `False`。

在本仓库根目录使用独立虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\autoflow.exe --help
```

图像匹配可安装 `.[vision]`，目标检测可安装 `.[yolo]`。OCR 按环境选择 `.[ocr-cpu]` 或 `.[ocr-gpu]`，不要同时安装两个后端。

使用 `autoflow --root <项目目录> list-scripts` 检查业务项目的脚本。脚本和资源由调用项目维护。只运行可信脚本。

## 与 AutoFlow Studio 联调

把本仓库和 [oooonmyoji](https://github.com/ChiYuKe/oooonmyoji) 放在同一父目录下，保留仓库目录名。在主项目根目录运行 `setup-dev.bat`，可将本 SDK 以可编辑方式安装到主项目的虚拟环境。更改 SDK 后，重启使用它的 Python 进程即可加载改动。

主项目的轻量安装包从本仓库源码构建 wheel，并核对 `config/requirements/autoflow.txt` 中固定的版本。升级 SDK 版本时，请同步检查主项目的版本约束、桌面加载器和打包测试。
