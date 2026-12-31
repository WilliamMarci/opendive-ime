# openDive Voice IME（独立语音输入法）

轻量级 GNOME 风格语音输入法 + 剪贴板 OCR，独立于 openDive 自动化项目，常驻仅是一个顶部托盘图标。

## 功能

- **托盘常驻 + 临时胶囊**：平时没有任何悬浮窗；触发语音/OCR 时底部出现 26px 胶囊（内容自适应宽度、阴影、GNOME 强调色光晕），不显示任何文字；结束后缩成 10px 圆点，静默 `dot_linger_s` 秒（默认 3 秒）后淡出消失。胶囊可拖动，松手靠近底部自动吸附。
- **纯图标状态**：听写中为麦克风 + 实时波形 + 右侧停止按钮（点击结束）；处理中为旋转进度；语音成功为绿色对勾；OCR 处理为强调色扫描框 + “T”扫描线，OCR 完成为绿色剪贴板对勾；错误为红色警示。
- **两种输入模式**：
  - **内联预输入（默认）**：独立 IBus 引擎 `opendive-voice`，不改 Rime 配置。听写时自动临时切换到该引擎（可在设置关闭改为手动输入源），实时改正结果作为预输入显示在光标处，停顿/结束时用 `commit_text` 直接落字，完成后自动恢复 Rime；应用不支持 IBus 时回退到悬浮窗粘贴。
  - **悬浮窗模式**：完全不切 IBus/Rime，停顿按句改正后通过剪贴板 + 虚拟键盘粘贴。
- **自动加标点（末尾不加）**：SenseVoice 自带标点 + 本地规则补标点（连接词/语气词前补逗号等，0ms），最终输出的最后一句末尾不加任何终止标点；流式分段时，上一段的结尾标点会延迟到下一段开始前再补发，所以段与段之间有标点、最后一段始终是无标点结尾。设置里可分别关闭“自动加标点 / 末尾不加标点”；OCR 不改变原文标点。
- **边说边输入、边说边改正**：说话时约每 0.75s 在 NPU 上识别当前片段并改正，内联模式实时更新光标处预输入；每个自然停顿把该句改正完成后提交并继续听下一句；松手/再按/尾部静音结束时，最后一句也必须完成识别 + 改正才输出，绝不输出未改正的原文。长句（>10s）用重叠窗口拼接，纠错按标点分块，默认最长录音 60 秒。
- **本地 NPU 自动改正**：规则清理（口头禅、重复、标点、自定义词典）+ MacBERT4CSC 同音/近音字纠错（NPU ~20ms）；可选 GGUF 大模型后端（llama-server，带改写防护校验）。
- **OCR**：`Ctrl+Alt+O` 读取剪贴板图片识别，只把结果复制到剪贴板；不是图片则静默忽略，也不加载模型。
- **全局热键**（GNOME 自定义快捷键，可在设置中录制）：语音输入默认 `Ctrl+Alt+V`，OCR 默认 `Ctrl+Alt+O`；物理助手键（evdev 583）按住说话、松手结束并等纠错完成后落字，轻按切换。
- **极轻后台 / 按需加载**：常驻托盘进程不导入 OpenVINO/模型；模型运行在独立 worker 子进程，仅在按热键时启动并预热，空闲 `model_idle_unload_s` 秒（默认 45，0 = 用完立即退出）后退出并释放内存。
- **外观与语言**：强调色默认跟随 GNOME `accent-color`（支持预设色板 / 自定义 hex），主题跟随 `color-scheme`；界面支持 中文 / English（字符串全部在 `src/opendive_ime/locale/*.xml`，代码不硬编码文案）；识别语言可选 自动 / 中文 / English；可隐藏托盘图标。
- **模型独立、路径可配**：模型不打包（deb 内置 30MB OCR 小模型），设置里可分别指定目录/文件。

| 用途 | 默认目录（`~/.config/opendive/models/`） | 说明 |
| :--- | :--- | :--- |
| 语音识别 | `~/.config/opendive/models/sensevoice/` | SenseVoice-Small INT8 ONNX（NPU ~0.35–0.47s / 句） |
| 自动改正 | `~/.config/opendive/models/corrector-csc/` | `model.xml` + `model.bin` + `vocab.txt`，或 Hugging Face 的 `model_fp16.onnx` + `vocab.txt`（NPU ~16–30ms） |
| OCR | `~/.config/opendive/models/ocr-ppocrv6/` | `PP-OCRv6_det_small.onnx` + `PP-OCRv6_rec_small.onnx`（NPU ~0.1–0.5s，大图自动分块拼接） |

## 使用（开发目录）

```bash
# 系统依赖（Ubuntu 26.04）：GTK3/GTK4/Adw/AppIndicator/IBus/GStreamer typelibs + python3-cairo
# sudo apt install python3-gi python3-gi-cairo python3-cairo gir1.2-gtk-3.0 gir1.2-gtk-4.0 \
#   gir1.2-adw-1 gir1.2-pango-1.0 gir1.2-ayatanaappindicator3-0.1 gir1.2-ibus-1.0 \
#   gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 gstreamer1.0-pulseaudio ibus
uv venv --system-site-packages .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e . --no-deps
# 也可以使用 pip：
# python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e . --no-deps

./scripts/start-ime.sh serve        # 启动托盘服务（或直接按全局热键自动拉起）
.venv/bin/opendive-ime settings     # 打开设置窗口（同时确保服务已启动）
.venv/bin/opendive-ime toggle       # 开始/结束语音输入
.venv/bin/opendive-ime ocr          # OCR 剪贴板图片到剪贴板
.venv/bin/opendive-ime download-models   # 从 Hugging Face 下载推荐模型
.venv/bin/opendive-ime ibus-install # 注册独立 IBus 引擎组件并重启 ibus
.venv/bin/opendive-ime status / doctor / quit
```

配置保存在 `~/.config/opendive/ime.json`，日志在 `~/.local/state/opendive/ime*.log`。

## 首次使用 & 模型下载

在设置 → 模型 → “推荐模型 · 下载”点击，或运行 `opendive-ime download-models`：

- 语音：`csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`（`model.int8.onnx`、`tokens.txt`）
- 纠错：`Xenova/macbert4csc-base-chinese`（`onnx/model_fp16.onnx`、`vocab.txt`）
- OCR：`PP-OCRv6_det_small.onnx` + `PP-OCRv6_rec_small.onnx`（随包内置，无需下载）

下载到 `~/.config/opendive/models/`（可用 `OPENDIVE_IME_MODELS_DIR` 覆盖），支持断点续传，`HF_ENDPOINT` 可切换镜像。也可以直接在设置里指定自己的模型目录。

## 打包 deb（含 desktop 与 icon）

```bash
./scripts/build-deb.sh
# 产物：dist/opendive-ime_0.2.0_amd64.deb（约 122MB）
sudo apt install ./dist/opendive-ime_0.2.0_amd64.deb
```

- 安装到 `/opt/opendive-ime`（应用源码 + 精简独立 venv + 内置 OCR 模型），desktop/icon 安装到 `/usr/share/applications/opendive-ime.desktop` 与 `/usr/share/icons/hicolor/.../opendive-ime.{svg,png}`；不含任何 `/home/amadeus` 路径。
- 面向 Ubuntu 26.04 amd64（Python 3.14），依赖 GTK3/GTK4/Adw/AppIndicator/GStreamer/IBus 等系统包；推荐安装系统 NPU 驱动（`intel-level-zero-npu`、`intel-driver-compiler-npu`，已写入 deb Recommends），不依赖任何 DSlocal 目录；NPU 驱动缺失时自动回退 GPU/CPU。
- 安装后从应用菜单打开 “openDive 语音输入法”，首次点击“推荐模型 · 下载”即可使用。
