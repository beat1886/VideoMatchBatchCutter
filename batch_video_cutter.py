import cv2
import numpy as np
import subprocess
import os
import sys
import json
import shutil
from pathlib import Path
import multiprocessing
from tqdm import tqdm

# ================= 配置区域 =================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, "input_videos")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output_videos")
END_IMAGE = os.path.join(SCRIPT_DIR, "end.png")
SEARCH_TIME = 20

# ---- 输出规范化（解决加密后 / 播放器拖进度条回跳）----
# 录屏类视频多为 VFR（可变帧率）且关键帧稀疏、间隔不均，加密工具按固定 GOP
# 重建索引时 seek 只能落到"最近的关键帧"，于是进度条一拖就回跳。
# 这里统一转成 CFR + 等距闭合 GOP，从源头把结构做干净。
# ---- 输出方式（只去片尾）----
# copy     = 视频流直拷，不重编码。只切掉片尾，画质零损失，速度极快（几十倍实时）。
#            裁剪点会对齐到切点之前最近的关键帧，因此可能多切掉 0~GOP 秒的正片，
#            绝对不会残留片尾。适用于已经规范过（关键帧等距）的视频。
# reencode = 重新编码，可精确到帧，但慢且有一次画质损失。源片关键帧稀疏时用这个。
CUT_MODE = "copy"

# 以下参数仅在 CUT_MODE = "reencode" 时生效
CFR_FPS = "auto"        # 恒定帧率。填数字(如 30)强制指定；"auto"=按源视频吸附到标准帧率
GOP_SECONDS = 2         # 固定关键帧间隔(秒)
VIDEO_CRF = 20          # CPU(libx264) 画质，20=实测与原片几乎无差
CPU_PRESET = "veryfast"
GPU_CQ = 20             # GPU(NVENC) 恒定质量档位
AUDIO_BITRATE = "96k"
VERIFY_OUTPUT = True    # 转码后用 ffprobe 复核 CFR 与 GOP 是否真的等距

# 创建一个全局的打印锁，防止多进程同时打印导致换行混乱
print_lock = multiprocessing.Lock()
# 每个进程只开 1 个 OpenCV 线程：多进程已经吃掉 CPU 核了，再让 OpenCV 内部开线程
# 会成倍放大内存与调度开销，8 进程 × 8 线程时极易 OutOfMemory。
try:
    cv2.setNumThreads(1)
except Exception:
    pass
# 匹配用的最大帧宽：把 1080p 缩到 960 再匹配，内存占用降到 1/4、速度提升约 4 倍，
# 对"整屏画面是否出现片尾标志"这种粗判断精度完全够用。
MATCH_MAX_WIDTH = 960
# ===========================================

def safe_print(*args, **kwargs):
    """带锁的安全打印函数"""
    with print_lock:
        print(*args, **kwargs)


def _free_ram_gb():
    """返回当前可用物理内存(GB)。取不到时给个保守默认值 4。"""
    try:
        if os.name == 'nt':
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullAvailPhys / (1024 ** 3)
    except Exception:
        pass
    return 4.0

def find_timestamp_in_video(video_path, end_image_path, search_duration=SEARCH_TIME):
    """
    在视频末尾的搜索窗口内定位片尾结束标志。
    策略（片尾锚定）：结束标志必须出现在视频的【最后一帧】，再向前回溯它
    连续出现片段的起点，作为裁剪时间点。
    这样可避免录屏类视频【开头】出现相同的播放器待机画面时被误判为片尾
    （误判会得到裁剪点 0，进而导致 ffmpeg 转码失败）。
    返回裁剪时间戳(秒)；结尾未出现标志或正片过短时返回 None。
    """
    if not os.path.exists(video_path) or not os.path.exists(end_image_path):
        return None
    # cv2.imread 在 Windows 上无法读取含中文的路径，改用 imdecode + fromfile
    try:
        end_img = cv2.imdecode(np.fromfile(end_image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        end_img = None
    if end_img is None:
        safe_print(f"[警告] 无法读取结束标志图片: {end_image_path}")
        return None
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or total_frames <= 0:
        cap.release()
        return None

    duration = total_frames / fps
    search_start_frame = int(max(0, duration - search_duration) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, search_start_frame)
    # 等比缩小后再做模板匹配：1080p 全尺寸 matchTemplate 内部要申请几十 MB 的
    # 浮点缓冲，8 进程并发时直接把内存打满（OpenCV Insufficient memory 崩溃）。
    scale = min(1.0, MATCH_MAX_WIDTH / float(width)) if width > 0 else 1.0
    match_w = max(16, int(round(width * scale)))
    match_h = max(16, int(round(height * scale)))
    match_size = (match_w, match_h)
    resized_template = cv2.resize(end_img, match_size)
    threshold = 0.85
    min_cut_duration = 1.0  # 裁剪后正片不足 1 秒视为无效，防止 ffmpeg 输出空视频

    frame_idx = search_start_frame
    final_score = -1.0       # 视频真实最后一帧与标志图的相似度
    seg_start = None         # 贴近结尾的片尾连续片段起点（秒，基于真实PTS）
    seg_start_pts = None     # 片尾首帧的真实PTS(秒)
    gap_frames = 0
    gap_tolerance = max(1, int(0.5 * fps))  # 片段内容许约 0.5 秒的单帧抖动
    pts_ok = False           # PTS 时间戳是否可用

    # 顺序读到真实结尾（不依赖总帧数 seek，避免越过文件末尾读不到帧）
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        pts_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if pts_sec > 0:
            pts_ok = True
        if scale < 1.0:
            frame = cv2.resize(frame, match_size, interpolation=cv2.INTER_AREA)
        result = cv2.matchTemplate(frame, resized_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        del result
        final_score = max_val
        if max_val >= threshold:
            if seg_start is None:
                seg_start = frame_idx / fps
                seg_start_pts = pts_sec
            gap_frames = 0
        elif seg_start is not None:
            gap_frames += 1
            if gap_frames > gap_tolerance:
                seg_start = None
                seg_start_pts = None
                gap_frames = 0
        frame_idx += 1
    cap.release()

    # 片尾标志必须出现在视频结尾，否则不做危险裁剪
    if final_score < threshold:
        return None
    if seg_start is None or seg_start < min_cut_duration:
        return None

    # 录屏多为可变帧率(VFR)，帧序号/平均帧率与真实时间戳存在秒级累计偏差，
    # 会导致裁剪点偏晚、输出残留片尾。优先使用每帧真实PTS。
    cut_time = seg_start_pts if (pts_ok and seg_start_pts) else seg_start
    if cut_time < min_cut_duration:
        return None

    safe_print(f"\n[匹配成功] {os.path.basename(video_path)} -> 裁剪点: {cut_time:.2f}s")
    return cut_time


# ============ FFmpeg 封装：统一做 CFR + 等距闭合 GOP 规范化 ============
STANDARD_FPS = (24, 25, 30, 48, 50, 60)
FFMPEG = shutil.which('ffmpeg') or 'ffmpeg'
FFPROBE = shutil.which('ffprobe') or 'ffprobe'


def run_cmd(cmd, timeout=3600):
    """统一的外部命令执行入口（Windows 下隐藏黑窗）。"""
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          encoding='utf-8', errors='ignore', timeout=timeout,
                          creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)


def probe_source_fps(input_path):
    """读源视频真实平均帧率。VFR 视频的 r_frame_rate 只是标称值，avg_frame_rate 才可信。"""
    try:
        res = run_cmd([FFPROBE, '-v', 'error', '-select_streams', 'v:0',
                       '-show_entries', 'stream=avg_frame_rate,r_frame_rate',
                       '-of', 'json', input_path], timeout=60)
        if res.returncode != 0:
            return 0.0
        stream = (json.loads(res.stdout or '{}').get('streams') or [{}])[0]
        for key in ('avg_frame_rate', 'r_frame_rate'):
            raw = str(stream.get(key, '0/1'))
            if '/' in raw:
                num, den = raw.split('/', 1)
                num, den = float(num or 0), float(den or 0)
                if den > 0 and num > 0:
                    return num / den
    except Exception:
        pass
    return 0.0


def resolve_output_fps(input_path):
    """决定输出恒定帧率：显式配置优先，auto 时吸附到最接近的标准帧率，避免无谓的补帧膨胀。"""
    if str(CFR_FPS).strip().lower() != 'auto':
        try:
            return max(1.0, float(CFR_FPS))
        except (TypeError, ValueError):
            safe_print(f"[警告] CFR_FPS={CFR_FPS} 非法，已回退为 auto")
    src_fps = probe_source_fps(input_path) or 30.0
    best = min(STANDARD_FPS, key=lambda f: abs(f - src_fps))
    if abs(best - src_fps) / best > 0.2:   # 15/12 这类非常规帧率原样保留
        best = round(src_fps, 3)
    return float(best)


def gop_frames(fps):
    """把 GOP 秒数换算成帧数，保证至少 1 帧，避免 keyint=0 非法。"""
    return max(1, int(round(fps * max(0.5, float(GOP_SECONDS)))))


def build_ffmpeg_cmd(input_path, output_path, cut_time, use_gpu, fps):
    """组装裁剪+规范化命令：CFR 恒定帧率、固定闭合 GOP、禁用场景切换关键帧。"""
    keyint = gop_frames(fps)
    cmd = [FFMPEG, '-hide_banner', '-i', input_path, '-to', f"{cut_time:.3f}",
           '-map', '0:v:0', '-map', '0:a?']
    if use_gpu:
        # NVENC 用 -rc vbr + -b:v 0 走恒定质量；-sc_threshold 0 关闭场景切换 IDR
        cmd += ['-c:v', 'h264_nvenc', '-preset', 'p5', '-rc', 'vbr',
                '-cq', str(GPU_CQ), '-b:v', '0',
                '-g', str(keyint), '-sc_threshold', '0', '-forced-idr', '1']
    else:
        cmd += ['-c:v', 'libx264', '-preset', CPU_PRESET, '-crf', str(VIDEO_CRF),
                '-pix_fmt', 'yuv420p', '-profile:v', 'high',
                '-x264-params',
                f"keyint={keyint}:min-keyint={keyint}:scenecut=0:open-gop=0:bframes=2:ref=1"]
    cmd += ['-fps_mode', 'cfr', '-r', f"{fps:g}",
            '-c:a', 'aac', '-b:a', AUDIO_BITRATE, '-ac', '2',
            '-movflags', '+faststart', '-map_metadata', '-1',
            '-y', output_path]
    return cmd


def verify_output(output_path, expect_fps):
    """转码后复核：是否真的 CFR、关键帧是否真的等距。跳进度条的根因就在这两项上。"""
    if not VERIFY_OUTPUT or not os.path.exists(output_path):
        return
    name = os.path.basename(output_path)
    try:
        res = run_cmd([FFPROBE, '-v', 'error', '-select_streams', 'v:0',
                       '-show_entries', 'stream=avg_frame_rate,r_frame_rate',
                       '-show_entries', 'format=duration',
                       '-show_entries', 'packet=pts_time,flags',
                       '-of', 'json', output_path], timeout=300)
        if res.returncode != 0:
            safe_print(f"[规范校验] ⚠️ {name}: ffprobe 读取失败")
            return
        info = json.loads(res.stdout or '{}')
        stream = (info.get('streams') or [{}])[0]
        raw_fps = str(stream.get('avg_frame_rate', '0/0'))
        if '/' in raw_fps:
            num, den = raw_fps.split('/', 1)
            real_fps = float(num) / float(den or 1) if float(den or 0) > 0 else 0.0
        else:
            real_fps = float(raw_fps or 0)

        keyframes, last = [], None
        for pkt in info.get('packets') or []:
            if 'K' in str(pkt.get('flags', '')):
                try:
                    t = float(pkt.get('pts_time'))
                except (TypeError, ValueError):
                    continue
                if last is not None:
                    keyframes.append(round(t - last, 3))
                last = t
        gop_txt = "关键帧不足 2 个"
        if keyframes:
            gop_txt = f"GOP {min(keyframes):.3f}~{max(keyframes):.3f} 秒"
        try:
            dur = float((info.get('format') or {}).get('duration', 0))
        except (TypeError, ValueError):
            dur = 0.0

        cfr_ok = abs(real_fps - expect_fps) <= 0.05
        gop_ok = (not keyframes) or (max(keyframes) - min(keyframes)) <= 0.05
        icon = "✅" if (cfr_ok and gop_ok) else "⚠️"
        head = f"[规范校验] {icon} {name}: {real_fps:.3f}fps"
        head += " (CFR)" if cfr_ok else f" (期望 {expect_fps:g}，实际并非恒定)"
        safe_print(f"{head} | 关键帧 {len(keyframes) + 1} 个 | {gop_txt} | 时长 {dur:.2f}s")
    except Exception as e:
        safe_print(f"[规范校验] ⚠️ {name}: {e}")


def list_keyframes(input_path):
    """返回视频流所有关键帧的 PTS 列表（秒，升序）。失败返回空列表。"""
    try:
        res = run_cmd([FFPROBE, '-v', 'error', '-select_streams', 'v:0',
                       '-skip_frame', 'nokey', '-show_entries', 'frame=pts_time',
                       '-of', 'csv=p=0', input_path], timeout=300)
        if res.returncode != 0:
            return []
        times = []
        for line in (res.stdout or '').splitlines():
            line = line.strip().rstrip(',')
            if not line:
                continue
            try:
                times.append(float(line))
            except ValueError:
                continue
        return sorted(times)
    except Exception:
        return []


def tail_marker_score(video_path, end_image_path, window=2.5):
    """检查视频结尾 window 秒内是否还有片尾标志，返回最高相似度。
    用于直拷后自检：末段还匹配得上片尾，说明切晚了，必须再往前切。"""
    if not end_image_path or not os.path.exists(end_image_path):
        return -1.0
    try:
        end_img = cv2.imdecode(np.fromfile(end_image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        end_img = None
    if end_img is None:
        return -1.0
    cap = cv2.VideoCapture(video_path)
    dur = probe_duration(video_path)
    if dur > window:
        cap.set(cv2.CAP_PROP_POS_MSEC, (dur - window) * 1000)
    best, tpl = -1.0, None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        scale = min(1.0, MATCH_MAX_WIDTH / float(w)) if w else 1.0
        size = (max(16, int(round(w * scale))), max(16, int(round(h * scale))))
        if tpl is None or tpl.shape[1] != size[0] or tpl.shape[0] != size[1]:
            tpl = cv2.resize(end_img, size)
        if scale < 1.0:
            fr = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
        score = cv2.minMaxLoc(cv2.matchTemplate(fr, tpl, cv2.TM_CCOEFF_NORMED))[1]
        if score > best:
            best = score
    cap.release()
    return best


def copy_cut(input_path, output_path, cut_time, end_image_path=None):
    """只去片尾：保留 [0, cut_time) 的正片，视频流直拷，不重编码。

    实现要点：
    - 用 -t 在包边界截断，切点直接取"片尾首帧之前一点点"，所以片尾一帧都不留。
      不用 -ss 前置：那样只能从关键帧起切，黑底片尾往往正好是一个关键帧，
      会把片尾整段带进输出（实测就是这样漏了 1.5 秒片尾）。
    - 切完自检：解码输出末 2.5 秒，如果还能匹配上片尾标志（>=0.85），
      说明切晚了，自动以 0.5 秒为步长往前重切，最多退 3 秒。
    - -avoid_negative_ts make_zero + -fflags +genpts：时间戳从 0 起算，
      避免二次封装/加密时时间轴错位导致拖进度条回跳。
    返回 (是否成功, 结果描述)。"""
    name = os.path.basename(input_path)
    src_dur = probe_duration(input_path)

    # 候选切点：先贴着片尾首帧切，不行再逐步往前退
    targets = [cut_time - 0.02]
    for k in range(1, 7):
        targets.append(cut_time - 0.5 * k)
    targets = [t for t in targets if t > 1.0]
    if not targets:
        return False, f"直拷切点过小（{cut_time:.2f}s），已跳过"

    last_err = ''
    used = None
    for target in targets:
        cmd = [FFMPEG, '-hide_banner', '-i', input_path,
               '-map', '0', '-c', 'copy', '-t', f"{target:.3f}",
               '-avoid_negative_ts', 'make_zero', '-fflags', '+genpts',
               '-movflags', '+faststart', '-map_metadata', '-1',
               '-y', output_path]
        try:
            result = run_cmd(cmd, timeout=1800)
        except Exception as e:
            last_err = f"直拷异常: {e}"
            continue
        if result.returncode != 0:
            last_err = ' | '.join((result.stderr or '').strip().splitlines()[-2:])
            continue

        out_dur = probe_duration(output_path)
        if out_dur <= 0.5:
            last_err = f"直拷结果异常（时长 {out_dur:.2f}s）"
            continue
        # 自检：末段不许再出现片尾标志
        score = tail_marker_score(output_path, end_image_path)
        if score >= 0.85:
            last_err = f"末段仍匹配片尾（相似度 {score:.2f}），继续前移切点"
            continue

        used = target
        safe_print(f"[直拷] ✅ {name}: {src_dur:.2f}s → {out_dur:.2f}s | 切点 {cut_time:.2f}s→{target:.2f}s | 末段片尾分 {score:.2f} | 无重编码")
        return True, f"去片尾后 {out_dur:.2f}s（原 {src_dur:.2f}s，流直拷无重编码）"

    return False, f"直拷失败（已尝试前移切点）: {last_err}"


def probe_duration(path):
    """读时长（秒），失败返回 0。"""
    try:
        res = run_cmd([FFPROBE, '-v', 'error', '-show_entries', 'format=duration',
                       '-of', 'json', path], timeout=120)
        if res.returncode != 0:
            return 0.0
        return float((json.loads(res.stdout or '{}').get('format') or {}).get('duration', 0) or 0)
    except Exception:
        return 0.0


def convert_and_cut_ffmpeg(input_path, output_path, cut_time, use_gpu, end_image_path=None):
    """裁剪 + 规范化转码。GPU 失败时自动回退 CPU 重试，保证任务不白跑。
    返回 (是否成功, 结果描述)。"""
    if str(CUT_MODE).strip().lower() == 'copy':
        return copy_cut(input_path, output_path, cut_time, end_image_path)

    fps = resolve_output_fps(input_path)
    gop_sec = gop_frames(fps) / fps
    detail = f"裁剪至 {cut_time:.2f}s | {fps:g}fps CFR | GOP {gop_sec:.2f}s"

    attempts = [(use_gpu, 'GPU 编码')]
    if use_gpu:
        attempts.append((False, 'CPU 回退编码'))

    last_err = ''
    for use_gpu_try, label in attempts:
        cmd = build_ffmpeg_cmd(input_path, output_path, cut_time, use_gpu_try, fps)
        try:
            result = run_cmd(cmd)
        except Exception as e:
            last_err = str(e)
            safe_print(f"[FFmpeg异常] {os.path.basename(input_path)} ({label}): {e}")
            continue
        if result.returncode == 0:
            if use_gpu_try != use_gpu:
                safe_print(f"[提示] {os.path.basename(input_path)}: NVENC 不可用，已自动回退 CPU 输出")
            verify_output(output_path, fps)
            return True, detail
        last_err = ' | '.join((result.stderr or '').strip().splitlines()[-3:])
        safe_print(f"[FFmpeg错误] {os.path.basename(input_path)} ({label}): {last_err}")
        if use_gpu_try:
            safe_print(f"[提示] {os.path.basename(input_path)}: 尝试 CPU 回退…")

    return False, f"FFmpeg 转码失败: {last_err}" if last_err else "FFmpeg 转码失败"


def process_single_video(args):
    """多进程/单进程调用的独立函数。任何异常都就地吞掉并返回失败，
    避免一个文件（坏片、内存不足）把整个进程池带崩导致程序闪退。"""
    index, video_file, output_dir, end_image_path, search_duration, use_gpu = args
    
    # 使用带锁的安全打印，确保每个任务输出独占一行
    safe_print(f"\n🎬 [任务 {index+1}] 开始处理: {video_file.name}")
    
    try:
        cut_time = find_timestamp_in_video(str(video_file), end_image_path, search_duration)
        if cut_time is None:
            return (index, video_file.name, False, "结尾未检测到结束标志(阈值0.85)，已跳过")
            
        output_filepath = os.path.join(output_dir, video_file.name)
        success, detail = convert_and_cut_ffmpeg(str(video_file), output_filepath, cut_time, use_gpu, end_image_path)
        return (index, video_file.name, success, detail)
    except MemoryError:
        return (index, video_file.name, False, "内存不足，已跳过（可减少并行数或用选项3）")
    except Exception as e:
        logger_msg = f"{type(e).__name__}: {str(e)[:120]}"
        safe_print(f"[异常] {video_file.name}: {logger_msg}")
        return (index, video_file.name, False, f"处理异常 {logger_msg}")


def batch_process(input_dir, output_dir, end_image_path, search_duration, mode):
    """
    mode: 1=CPU多核并行, 2=GPU单核, 3=CPU单核非并行
    """
    if not os.path.exists(input_dir):
        safe_print("❌ 输入文件夹不存在！")
        return
    if not os.path.exists(end_image_path):
        safe_print(f"❌ 结束标志图片不存在: {end_image_path}")
        safe_print("   请确认 end.png 与脚本位于同一目录，再重新运行。")
        return
    os.makedirs(output_dir, exist_ok=True)
    
    extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.mpeg', '.mpg']
    video_files = [f for f in Path(input_dir).iterdir() if f.suffix.lower() in extensions and f.is_file()]
    video_files.sort()
    
    if not video_files: 
        safe_print("⚠️ 无视频文件")
        return

    # 根据模式设定进程数和描述
    if mode == 1:
        cpu = multiprocessing.cpu_count()
        # 按可用内存封顶：降采样匹配后单进程峰值约 160MB，加上 ffmpeg 子进程
        # 实测约 300MB/进程，这里按 450MB 估，留出余量，避免 OutOfMemory 闪退。
        free_gb = _free_ram_gb()
        by_ram = max(1, int(free_gb // 0.45))
        processes = max(1, min(cpu, len(video_files), by_ram, 6))
        use_gpu = False
        mode_str = f"💻 CPU 稳定模式 (开启 {processes} 进程并行，可用内存 {free_gb:.1f}GB)"
    elif mode == 2:
        processes = 1
        use_gpu = True
        mode_str = "🚀 GPU 加速模式 (单核运行)"
        if str(CUT_MODE).lower() == 'copy':
            mode_str += "｜当前为流直拷，GPU 不参与编码"
    else: # mode == 3
        processes = 1
        use_gpu = False
        mode_str = "💻 CPU 稳定模式 (单核非并行)"

    safe_print(f"📂 找到 {len(video_files)} 个视频，当前模式：{mode_str}\n")

    tasks = [(i, f, output_dir, end_image_path, search_duration, use_gpu) for i, f in enumerate(video_files)]
    
    final_results = []
    # 进度条 position=1 固定在底部，desc 根据模式动态变化
    desc_text = "总体处理进度" if mode != 3 else "处理中"
    
    # 如果是单核模式（选项2或3），直接用普通循环，避免多进程开销，日志更干净
    if mode in [2, 3]:
        for task in tqdm(tasks, desc=desc_text, position=1, leave=True):
            result = process_single_video(task)
            final_results.append(result)
    else:
        # 多核并行模式（选项1），使用进程池
        with multiprocessing.Pool(processes=processes) as pool:
            for result in tqdm(pool.imap(process_single_video, tasks, chunksize=1), total=len(tasks), desc=desc_text, position=1, leave=True):
                final_results.append(result)
        
    final_results.sort(key=lambda x: x[0])
    
    # 打印最终报告
    safe_print("\n" + "="*60)
    safe_print("📊 处理结果报告 (按文件顺序排列)")
    safe_print("="*60)
    
    success_count = 0
    for index, filename, success, msg in final_results:
        status_icon = "✅" if success else "❌"
        safe_print(f"{status_icon} [{index+1:02d}] {filename:<40} | {msg}")
        if success: success_count += 1
        
    safe_print("="*60)
    safe_print(f"🏁 全部任务结束 | 成功: {success_count} / 总数: {len(video_files)}")


if __name__ == "__main__":
    # 检查 FFmpeg / FFprobe（FFprobe 仅用于转码后规范校验，缺失不影响出片）
    try:
        subprocess.run([FFMPEG, '-version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        safe_print("❌ 未找到 FFmpeg，请确保已添加到环境变量")
        input("按回车退出...")
        sys.exit(1)

    try:
        subprocess.run([FFPROBE, '-version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        safe_print("⚠️ 未找到 FFprobe，转码后不做 CFR/GOP 校验（建议装完整版 FFmpeg）")

    # --- 交互式菜单 ---
    print("=" * 45)
    print("   视频批量去片尾工具")
    print("=" * 45)
    mode_txt = "流直拷·不重编码（画质零损失，速度极快）" if str(CUT_MODE).lower() == 'copy' \
        else f"重新编码·CFR {CFR_FPS} + GOP {GOP_SECONDS}s + CRF {VIDEO_CRF}"
    print(f"   当前方式: {mode_txt}")
    print("=" * 45)
    copy_mode = str(CUT_MODE).strip().lower() == 'copy'
    if copy_mode:
        # 直拷没有任何编码环节，GPU 无从参与，只保留纯 CPU 的两种并行度
        print("1. CPU 多核并行 (推荐，进程数按可用内存自动决定)")
        print("2. CPU 单核非并行 (最稳，日志输出最清晰)")
    else:
        print("1. CPU 多核并行 (极速，适合大批量处理)")
        print("2. GPU 硬件加速 (最快，需 NVIDIA 显卡)")
        print("3. CPU 单核非并行 (最稳，日志输出最清晰)")
    print("=" * 45)

    prompt = "请输入选项 (1 / 2) [默认 1]: " if copy_mode else "请输入选项 (1 / 2 / 3) [默认 1]: "
    choice = input(prompt).strip()

    # 默认为 1；直拷模式下 2（或 3）都是单核，重编码模式下 2=GPU、3=单核
    run_mode = 1
    if copy_mode:
        if choice in ('2', '3'):
            run_mode = 3
    elif choice == '2':
        run_mode = 2
    elif choice == '3':
        run_mode = 3

    batch_process(INPUT_DIR, OUTPUT_DIR, END_IMAGE, SEARCH_TIME, run_mode)

    print("\n按回车键退出...")
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        # 非交互运行（管道/双击后 stdin 被关闭）时不要抛 traceback
        pass