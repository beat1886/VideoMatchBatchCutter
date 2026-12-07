# 批量视频裁剪片尾工具 · 项目说明

## 仓库现状

本仓库原有的**全部代码、图片与配置文件均已删除**，当前只保留这一份说明文件。

原项目的完整代码仍保留在 Git 历史里，需要时可以随时找回：

```bash
git log --oneline          # 查看历史提交
git checkout 7984c68       # 回到清空前的最后一次提交
```

## 这个项目原来做什么

一个基于 Python + OpenCV + FFmpeg 的批量视频处理工具。它会自动扫描视频结尾的一段时间，用模板匹配找出「片尾结束画面」出现的位置，再把该时间点之后的画面裁掉，并统一转码成兼容性最好的 H.264 MP4。

适合的场景：录播课、连载视频末尾都带一段固定的品牌片尾，需要批量去掉。

## 原有核心功能

| 能力 | 说明 |
| --- | --- |
| 智能片尾定位 | OpenCV 模板匹配，相似度阈值 0.85，默认在结尾 20 秒范围内搜索 |
| CPU 多核并行 | `multiprocessing.Pool`，并行数取 CPU 核心数，适合大批量 |
| GPU 硬件加速 | 调用 `h264_nvenc`（preset p5 / cq 21 / vbr），需 NVIDIA 显卡 |
| CPU 单核稳定模式 | 队列 + 单进程消费，日志顺序清晰，适合长时间跑 |
| 统一转码 | 输出统一 H.264 MP4，跨设备、跨平台均可播放 |
| 移除元信息 | FFmpeg 加 `-map_metadata -1`，输出文件不携带原始元数据 |
| 便携部署 | 已适配 PyInstaller，优先使用同目录 `ffmpeg.exe` 或 `bin/ffmpeg.exe`，找不到再回退系统 PATH |

## 原有目录结构

```text
project_root/
├── batch_video_cutter.py        # 主程序
├── end.png                      # 片尾标志图（模板）
├── input_videos/                # 待处理视频（自行放入）
├── output_videos/               # 输出目录（自动生成）
├── 一键清空输入和输出目录.bat     # 清理脚本
└── 使用cpu/
    └── batch_video_cutter.py    # CPU 专版脚本
```

## 原有运行环境

- Python 3.6 及以上
- FFmpeg（加入系统 PATH，或与脚本放在同一目录）
- 依赖安装：`pip install opencv-python numpy tqdm`
- 启动：`python batch_video_cutter.py`，按交互菜单选择 1 / 2 / 3 三种运行模式

## 原有可调参数

脚本顶部「配置区域」：

- `INPUT_DIR` / `OUTPUT_DIR`：输入与输出目录
- `END_IMAGE`：片尾标志图片名，默认 `end.png`
- `SEARCH_TIME`：在视频结尾多少秒内搜索，默认 20

---

本说明文件用于在原代码清空后保留项目档案信息。
