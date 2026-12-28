# AutoFlow Device SDK

独立的设备自动化 SDK，需要 Python 3.11 或更高版本。

在本仓库根目录使用独立虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\autoflow.exe --help
```

图像匹配可安装 `.[vision]`，目标检测可安装 `.[yolo]`。OCR 按环境选择 `.[ocr-cpu]` 或 `.[ocr-gpu]`，不要同时安装两个后端。

使用 `autoflow --root <项目目录> list-scripts` 检查业务项目的脚本。脚本和资源由调用项目维护。只运行可信脚本。
