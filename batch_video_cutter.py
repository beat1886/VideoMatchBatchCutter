import cv2
import subprocess
import os
import sys
from pathlib import Path
import multiprocessing
from multiprocessing import Queue
import time

# 强制 UTF-8 输出，避免 Windows GBK 控制台 emoji 编码崩溃
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
        sys.stdin.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ================= 配置区域 =================
# 兼容 PyInstaller 打包后的 exe 运行时路径
if getattr(sys, 'frozen', False):
    SCRIPT_DIR = os.path.dirname(sys.executable)
else:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_DIR = os.path.join(SCRIPT_DIR, "input_videos")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output_videos")
END_IMAGE = "end.png"
SEARCH_TIME = 20
# ===========================================

def get_ffmpeg_path():
    """优先使用同目录下的 ffmpeg.exe，找不到再从系统 PATH 查找"""
    # 1. 先找同目录下的 ffmpeg.exe
    local_ffmpeg = os.path.join(SCRIPT_DIR, "ffmpeg.exe")
    if os.path.exists(local_ffmpeg):
        return local_ffmpeg
    # 2. 再找同目录下的 bin/ffmpeg.exe
    local_ffmpeg_bin = os.path.join(SCRIPT_DIR, "bin", "ffmpeg.exe")
    if os.path.exists(local_ffmpeg_bin):
        return local_ffmpeg_bin
    # 3. 最后退回系统 PATH
    return "ffmpeg"

def move_cursor_to_top():
    """将光标移动到控制台最顶部，准备原地刷新"""
    print("\033[H", end="")

def draw_interface(video_files, results, cpu_processing_set, gpu_processing_set, mode_str, start_time):
    FIXED_VISUAL_WIDTH = 44
    spinners = ['\\', '|', '/', '-']
    spinner_char = spinners[int(time.time() * 2) % 4]

    def get_visual_len(text):
        length = 0
        for c in text:
            if '\u4e00' <= c <= '\u9fff' or c in '【】（）《》':
                length += 2
            else:
                length += 1
        return length

    def format_filename(name):
        v_len = get_visual_len(name)
        if v_len > FIXED_VISUAL_WIDTH:
            target_len = FIXED_VISUAL_WIDTH - 3
            current_len = 0
            truncated = ""
            for c in name:
                cl = 2 if ('\u4e00' <= c <= '\u9fff' or c in '【】（）《》') else 1
                if current_len + cl > target_len:
                    break
                truncated += c
                current_len += cl
            # 先截断加省略号
            s = truncated + "..."
            # 重点：截断后也强制补空格到固定宽度
            s_len = get_visual_len(s)
            pad = FIXED_VISUAL_WIDTH - s_len
            return s + " " * pad
        else:
            pad = FIXED_VISUAL_WIDTH - v_len
            return name + " " * pad

    total = len(video_files)
    done = len(results)
    percent = int((done / total) * 100) if total > 0 else 0
    elapsed = int(time.time() - start_time)

    move_cursor_to_top()
    print("=" * 85)
    print(f"  视频批量转码裁剪工具 | 模式: {mode_str}")
    print("=" * 85)

    for i, path in enumerate(video_files):
        res = next((r for r in results if r[0] == i), None)
        if res:
            status = f"✅ 成功 ({res[3]})" if res[2] else f"❌ 失败 ({res[3]})"
        elif i in gpu_processing_set:
            status = f"{spinner_char} GPU硬件编码裁剪"
        elif i in cpu_processing_set:
            status = f"{spinner_char} CPU逐帧匹配片尾"
        else:
            status = "⏳ 排队等待处理"

        name = os.path.basename(path)
        fmt_name = format_filename(name)
        print(f"[{i+1:02d}/{total}] {fmt_name} {status}")

    print("-" * 85)
    bar_len = 45
    filled = int(bar_len * done // total) if total else 0
    bar = '█' * filled + '-' * (bar_len - filled)
    print(f"总进度: |{bar}| {percent}%  已完成 {done}/{total}  耗时 {elapsed}秒")
    print("=" * 85)
    print()

def find_timestamp_in_video(video_path, end_image_path, search_duration=5):
    if not os.path.exists(video_path) or not os.path.exists(end_image_path):
        return None
    end_img = cv2.imread(end_image_path)
    if end_img is None:
        return None
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or total_frames <= 0:
        cap.release()
        return None
    duration = total_frames / fps
    start_frame = int(max(0, duration - search_duration) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    tmpl = cv2.resize(end_img, (w, h))
    target = None
    idx = start_frame
    while True:
        ret, frame = cap.read()
        if not ret: break
        res = cv2.matchTemplate(frame, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        if max_val >= 0.85:
            target = idx / fps
            break
        idx += 1
    cap.release()
    return target

def convert_and_cut_ffmpeg(in_path, out_path, cut_time, use_gpu):
    ffmpeg_exe = get_ffmpeg_path()
    if use_gpu:
        cmd = [
            ffmpeg_exe, '-hwaccel', 'cuda', '-i', in_path, '-to', str(cut_time),
            '-c:v', 'h264_nvenc', '-preset', 'p5', '-cq', '21', '-rc', 'vbr',
            '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', '-y', out_path
        ]
    else:
        cmd = [
            ffmpeg_exe, '-i', in_path, '-to', str(cut_time),
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', 23,
            '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', '-y', out_path
        ]
    try:
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags, timeout=3600)
        return True
    except Exception:
        return False

def cpu_worker(task_queue, result_queue, update_queue, end_image_path, search_duration):
    while True:
        task = task_queue.get()
        if task is None: break
        idx, f = task
        update_queue.put(("cpu_start", idx))
        cut_time = find_timestamp_in_video(f, end_image_path, search_duration)
        update_queue.put(("cpu_end", idx))
        result_queue.put((idx, f, cut_time))

def gpu_worker(result_queue, output_dir, final_results, lock, update_queue):
    while True:
        task = result_queue.get()
        if task is None: break
        idx, f, cut_time = task
        update_queue.put(("gpu_start", idx))
        out = os.path.join(output_dir, os.path.basename(f))
        if cut_time is None:
            with lock:
                final_results.append((idx, os.path.basename(f), False, "未匹配到片尾"))
        else:
            ok = convert_and_cut_ffmpeg(f, out, cut_time, use_gpu=True)
            with lock:
                final_results.append((idx, os.path.basename(f), ok, f"裁剪至 {cut_time:.2f}s"))
        update_queue.put(("gpu_end", idx))

def process_single_video(args):
    index, video_file, output_dir, end_image_path, search_duration, use_gpu = args
    cut_time = find_timestamp_in_video(str(video_file), end_image_path, search_duration)
    if cut_time is None:
        return (index, video_file.name, False, "未找到结束标志(阈值0.85)")
    output_filepath = os.path.join(output_dir, video_file.name)
    success = convert_and_cut_ffmpeg(str(video_file), output_filepath, cut_time, use_gpu)
    if success:
        return (index, video_file.name, True, f"裁剪至 {cut_time:.2f}s")
    else:
        return (index, video_file.name, False, "FFmpeg 转码失败")

def batch_process(input_dir, output_dir, end_image_path, search_duration, mode):
    if not os.path.exists(input_dir):
        print("❌ 输入文件夹不存在！")
        return
    os.makedirs(output_dir, exist_ok=True)

    extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.mpeg', '.mpg']
    video_files = [f for f in Path(input_dir).iterdir() if f.suffix.lower() in extensions and f.is_file()]
    video_files.sort()
    if not video_files:
        print("⚠️ 无视频文件")
        return

    start_time = time.time()
    final_results = []

    # 1 - CPU 多核并行
    if mode == 1:
        processes = min(multiprocessing.cpu_count(), len(video_files))
        use_gpu = False
        mode_str = f"CPU 多核并行 ({processes}进程)"
        tasks = [(i, f, output_dir, end_image_path, search_duration, use_gpu) for i, f in enumerate(video_files)]
        with multiprocessing.Pool(processes=processes) as pool:
            for _, res in enumerate(pool.imap(process_single_video, tasks, chunksize=1)):
                final_results.append(res)

    # 2 - GPU 硬件加速
    elif mode == 2:
        files = [str(f) for f in video_files]
        mgr = multiprocessing.Manager()
        results = mgr.list()
        cpu_proc = mgr.list()
        gpu_proc = mgr.list()
        update_queue = Queue()

        cpu_n = 6
        gpu_n = 2
        mode_str = f"GPU 硬件加速流水线 (CPU:{cpu_n} + GPU:{gpu_n})"

        task_queue = Queue()
        result_queue = Queue()

        cpu_list = []
        for _ in range(cpu_n):
            p = multiprocessing.Process(target=cpu_worker, args=(task_queue, result_queue, update_queue, end_image_path, search_duration))
            cpu_list.append(p)
            p.start()

        gpu_list = []
        lock = mgr.Lock()
        for _ in range(gpu_n):
            p = multiprocessing.Process(target=gpu_worker, args=(result_queue, output_dir, results, lock, update_queue))
            gpu_list.append(p)
            p.start()

        for i in range(len(files)):
            task_queue.put((i, files[i]))

        while len(results) < len(files):
            updated = False
            while not update_queue.empty():
                t, idx = update_queue.get()
                if t == "cpu_start" and idx not in cpu_proc:
                    cpu_proc.append(idx)
                elif t == "cpu_end" and idx in cpu_proc:
                    cpu_proc.remove(idx)
                elif t == "gpu_start" and idx not in gpu_proc:
                    gpu_proc.append(idx)
                elif t == "gpu_end" and idx in gpu_proc:
                    gpu_proc.remove(idx)
                updated = True
            if updated:
                draw_interface(video_files, results, cpu_proc, gpu_proc, mode_str, start_time)
            time.sleep(0.1)

        for _ in cpu_list: task_queue.put(None)
        for _ in gpu_list: result_queue.put(None)
        for p in cpu_list: p.join()
        for p in gpu_list: p.join()
        final_results = list(results)

    # 3 - CPU+GPU 流水线
    elif mode == 3:
        files = [str(f) for f in video_files]
        mgr = multiprocessing.Manager()
        results = mgr.list()
        cpu_proc = mgr.list()
        gpu_proc = mgr.list()
        update_queue = Queue()

        cpu_n = 6
        gpu_n = 2
        mode_str = f"CPU+GPU 流水线 (CPU:{cpu_n}核 + GPU:{gpu_n}进程)"

        task_queue = Queue()
        result_queue = Queue()

        cpu_list = []
        for _ in range(cpu_n):
            p = multiprocessing.Process(target=cpu_worker, args=(task_queue, result_queue, update_queue, end_image_path, search_duration))
            cpu_list.append(p)
            p.start()

        gpu_list = []
        lock = mgr.Lock()
        for _ in range(gpu_n):
            p = multiprocessing.Process(target=gpu_worker, args=(result_queue, output_dir, results, lock, update_queue))
            gpu_list.append(p)
            p.start()

        for i in range(len(files)):
            task_queue.put((i, files[i]))

        while len(results) < len(files):
            updated = False
            while not update_queue.empty():
                t, idx = update_queue.get()
                if t == "cpu_start" and idx not in cpu_proc:
                    cpu_proc.append(idx)
                elif t == "cpu_end" and idx in cpu_proc:
                    cpu_proc.remove(idx)
                elif t == "gpu_start" and idx not in gpu_proc:
                    gpu_proc.append(idx)
                elif t == "gpu_end" and idx in gpu_proc:
                    gpu_proc.remove(idx)
                updated = True
            if updated:
                draw_interface(video_files, results, cpu_proc, gpu_proc, mode_str, start_time)
            time.sleep(0.1)

        for _ in cpu_list: task_queue.put(None)
        for _ in gpu_list: result_queue.put(None)
        for p in cpu_list: p.join()
        for p in gpu_list: p.join()
        final_results = list(results)

    # 4 - CPU 单核调试
    elif mode == 4:
        mode_str = "CPU 单核调试"
        use_gpu = False
        tasks = [(i, f, output_dir, end_image_path, search_duration, use_gpu) for i, f in enumerate(video_files)]
        for task in tasks:
            res = process_single_video(task)
            final_results.append(res)

    # 最终报告
    print("\n" * 5)
    print("=" * 70)
    print("📊 处理结果最终报告 (按文件顺序排列)")
    print("=" * 70)

    success_count = 0
    for index, filename, success, msg in final_results:
        status_icon = "✅" if success else "❌"
        print(f"{status_icon} [{index+1:02d}] {filename:<35} | {msg}")
        if success:
            success_count += 1

    print("=" * 70)
    print(f"🏁 全部任务结束 | 成功: {success_count} / 总数: {len(video_files)}")

def main():
    """主程序入口"""
    try:
        # 检查 FFmpeg（优先使用同目录下的）
        ffmpeg_exe = get_ffmpeg_path()
        try:
            subprocess.run([ffmpeg_exe, '-version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError:
            print("❌ 未找到 FFmpeg！请将 ffmpeg.exe 放到程序同目录下，或确保系统已安装 FFmpeg")
            input("\n程序出现错误，按回车键退出...")
            sys.exit(1)

        # 4个选项菜单
        print("============================================================")
        print("            视频批量转码裁剪工具")
        print("============================================================")
        print(" 1 - CPU 多核并行")
        print(" 2 - GPU 硬件加速")
        print(" 3 - CPU+GPU 流水线（分别并行处理）")
        print(" 4 - CPU 单核调试")
        print("============================================================")
        choice = input("请选择模式 [1/2/3/4]，默认3：").strip()

        run_mode = 3
        if choice == "1":
            run_mode = 1
        elif choice == "2":
            run_mode = 2
        elif choice == "4":
            run_mode = 4

        batch_process(INPUT_DIR, OUTPUT_DIR, END_IMAGE, SEARCH_TIME, run_mode)

    except Exception as e:
        print(f"\n❌ 程序运行出错：{e}")

    input("\n任务结束，按回车键退出...")

if __name__ == "__main__":
    main()
