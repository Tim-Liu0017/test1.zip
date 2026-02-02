import os
import os.path as osp
import time
import shutil
import argparse
import logging
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed


def run_ffmpeg_command(cmd, task_id):
    """执行单个ffmpeg编码命令"""
    try:
        start_time = time.time()
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            check=True
        )
        duration = time.time() - start_time
        logging.info(f"Task {task_id} completed in {duration:.2f}s")
        return True, task_id, duration
    except subprocess.CalledProcessError as e:
        logging.error(f"Task {task_id} failed: {e}")
        logging.error(f"Command: {cmd}")
        logging.error(f"Error output: {e.stderr}")
        return False, task_id, 0


def encode_yuv_to_video(tasks, max_workers=None):
    """并行执行多个ffmpeg编码任务"""
    if max_workers is None:
        max_workers = min(os.cpu_count(), len(tasks))
    
    logging.info(f"Starting encoding with {max_workers} workers for {len(tasks)} tasks")
    
    completed_tasks = 0
    failed_tasks = 0
    total_duration = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {
            executor.submit(run_ffmpeg_command, cmd, task_id): (cmd, task_id)
            for cmd, task_id in tasks
        }
        
        for future in as_completed(future_to_task):
            success, task_id, duration = future.result()
            if success:
                completed_tasks += 1
                total_duration += duration
            else:
                failed_tasks += 1
    
    avg_duration = total_duration / completed_tasks if completed_tasks > 0 else 0
    logging.info(f"Encoding completed: {completed_tasks} success, {failed_tasks} failed, "
                f"avg time per task: {avg_duration:.2f}s")
    
    return completed_tasks, failed_tasks


def encode_images_to_video(base_dir, out_dir, frame_start, frame_end,
                           group_size, qp_scales, qp_opacity, qp_dc, qp_sh_rest, qp_means, qp_quats, codec, max_workers=None):
    
    os.makedirs(out_dir, exist_ok=True)
    
    group_num = int((frame_end - frame_start) / group_size) + 1
    
    logging.info(f"Starting video encoding process (merged channels)")
    logging.info(f"Input: {base_dir}")
    logging.info(f"Output: {out_dir}")
    logging.info(f"Frame range: {frame_start} to {frame_end}")
    logging.info(f"Group size: {group_size}, Groups: {group_num}")
    logging.info(f"QP scales: {qp_scales}, QP opacity: {qp_opacity}, QP dc: {qp_dc}, QP sh_rest: {qp_sh_rest}, QP means: {qp_means}, QP quats: {qp_quats}, Codec: {codec}")
    
    tasks = []
    task_counter = 0
    
    for group in range(group_num):
        group_input_path = os.path.join(base_dir, f"group{group}", "yuv")
        group_output_path = os.path.join(out_dir, f"group{group}")
        os.makedirs(group_output_path, exist_ok=True)
        
        metadata_path = os.path.join(group_input_path, "metadata.json")
        if not os.path.exists(metadata_path):
            logging.warning(f"Metadata not found for group {group}: {metadata_path}")
            continue
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        for attr_name, attr_info in metadata.items():
            if attr_name == "pca":
                continue
            
            W = attr_info['width']
            H = attr_info['height']
            pix_fmt = attr_info.get('pix_fmt', 'yuv420p')
            
            mp4_output = os.path.join(group_output_path, f"{attr_name}.mp4")
            
            task_counter += 1
            task_id = f"group{group}_{attr_name}_task{task_counter}"
            if attr_name == 'scales':
                current_qp = qp_scales
            elif attr_name == 'opacity':
                current_qp = qp_opacity
            elif attr_name == 'sh0':
                current_qp = qp_dc
            elif attr_name.startswith('means'):
                current_qp = qp_means
            elif attr_name == "quats":
                current_qp = qp_quats
            elif attr_name == 'quats_idx':
                current_qp = 0
            else:
                current_qp = 22  # 默认值
            
            # ★ 关键：根据 pix_fmt 选择输入/输出像素格式 ★
            input_pix_fmt = pix_fmt
            output_pix_fmt = pix_fmt
            
            yuv_file = os.path.join(group_input_path, f"group{group}_{attr_name}.yuv")
            cmd = (f"ffmpeg -nostdin -f rawvideo -pix_fmt {input_pix_fmt} -s {W}x{H} "
                   f"-i {yuv_file} "
                   f"-c:v {codec} -pix_fmt {output_pix_fmt} -qp {current_qp} "
                   f"{mp4_output} -y")

            tasks.append((cmd, task_id))
        
        shutil.copy(metadata_path, os.path.join(group_output_path, "metadata.json"))
    
    logging.info(f"Prepared {len(tasks)} encoding tasks")
    start_time = time.time()
    completed, failed = encode_yuv_to_video(tasks, max_workers=max_workers)
    total_time = time.time() - start_time
    
    logging.info(f"Total encoding time: {total_time:.2f}s")
    logging.info(f"Successfully encoded: {completed}/{len(tasks)} videos")
    
    if failed > 0:
        logging.warning(f"Failed to encode {failed} videos. Check the log for details.")
    
    for json_file in ['min_max.json', 'group_info.json']:
        src = os.path.join(base_dir, json_file)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out_dir, json_file))
    
    # calculate total video size
    total_video_size = 0
    for root, dirs, files in os.walk(out_dir):
        for file in files:
            if file.endswith('.mp4'):
                total_video_size += os.path.getsize(os.path.join(root, file))
    
    logging.info(f"Total MP4 video size: {total_video_size / (1024**2):.2f} MB")
    logging.info(f"Number of video files: {len(tasks)}")
    logging.info("Encoding process completed successfully")
    return total_video_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YUV → MP4 视频编码（合并通道版本）")
    parser.add_argument("-i", "--input", type=str, 
                        default="output/mv-motion/p2_guitar/feature_image")
                        # default="output/lhm/boxing1/feature_image")
    parser.add_argument("-o", "--output", type=str, 
                        default="output/mv-motion/p2_guitar/feature_video")
                        # default="output/lhm/boxing1/feature_video")
    parser.add_argument("--frame_start", type=int, default=0)
    parser.add_argument("--frame_end", type=int, default=19)
    parser.add_argument("--group_size", type=int, default=20)
    parser.add_argument("--qp_scales", type=int, default=20, help="编码质量参数（越小质量越高）")
    parser.add_argument("--qp_opacity", type=int, default=22, help="编码质量参数（越小质量越高）")
    parser.add_argument("--qp_dc", type=int, default=22, help="编码质量参数（越小质量越高）")
    parser.add_argument("--qp_sh_rest", type=int, default=22, help="编码质量参数（越小质量越高）")
    parser.add_argument("--qp_means", type=int, default=0, help="编码质量参数（越小质量越高）")
    parser.add_argument("--qp_quats", type=int, default=0, help="编码质量参数（越小质量越高）")
    parser.add_argument("--codec", type=str, default="libx264", help="视频编码器")
    parser.add_argument("--max_workers", type=int, default=None)
    parser.add_argument("--log_level", type=str, default="INFO")
    
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('encode_sogs_vbp_video_merged.log', mode='w')
        ]
    )
    
    encode_images_to_video(
        base_dir=args.input,
        out_dir=args.output,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        group_size=args.group_size,
        qp_scales=args.qp_scales, qp_opacity=args.qp_opacity, qp_dc=args.qp_dc, qp_sh_rest=args.qp_sh_rest, qp_means=args.qp_means, qp_quats=args.qp_quats,
        codec=args.codec,
        max_workers=args.max_workers
    )