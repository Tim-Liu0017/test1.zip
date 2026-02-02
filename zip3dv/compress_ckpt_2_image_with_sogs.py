import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
import json
import argparse
import time
import logging
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

from utils.codec_utils import *



def compute_frame_data(splats, frame_idx, xyz_bits, dc_bits, sh_rest_bits, scales_bits, opacity_bits, quats_bits, pca_dim):
    """
    计算单帧数据 - 合并通道版本 (Static)
    返回: image_size, local_min_max
    """
    num_points = len(splats['means'])
    image_size = int(np.sqrt(num_points))
    if image_size * image_size != num_points:
        raise ValueError(f"Error: vertex count {num_points} is not a perfect square. Crop before compression.")
    
    local_min_max = {}
    local_min_max[f'{frame_idx}_num'] = num_points
    yuv_buffers = {}

    # ================== 1. means（3通道合并为RGB）==================
    data = splats['means']
    if xyz_bits > 8:
        means_rgb_high = np.zeros((image_size * image_size, 3), dtype=np.uint8)
        
        low_bits = xyz_bits - 8
        if low_bits <= 8:
            low_dtype = np.uint8
        elif low_bits <= 16:
            low_dtype = np.uint16
        else:
            raise ValueError(f"xyz_bits {xyz_bits} too large (low_bits > 16)")
            
        means_rgb_low = np.zeros((image_size * image_size, 3), dtype=low_dtype)

        for ch in range(3):
            ch_data = data[:, ch]
            normalized, min_val, max_val = normalize_channel(ch_data, xyz_bits)
            
            shift = low_bits
            normalized_low = normalized & ((1 << shift) - 1)
            normalized_high = (normalized >> shift) & 0xFF
            
            local_min_max[f'{frame_idx}_means_{ch}_min'] = min_val
            local_min_max[f'{frame_idx}_means_{ch}_max'] = max_val

            padded_high = np.zeros(image_size * image_size, dtype=np.uint8)
            padded_high[:len(normalized)] = normalized_high.astype(np.uint8)
            means_rgb_high[:, ch] = padded_high
            
            padded_low = np.zeros(image_size * image_size, dtype=low_dtype)
            padded_low[:len(normalized)] = normalized_low.astype(low_dtype)
            means_rgb_low[:, ch] = padded_low

        means_image_high = means_rgb_high.reshape((image_size, image_size, 3))
        means_image_low = means_rgb_low.reshape((image_size, image_size, 3))
        Y_high, U_high, V_high = encode_rgb_to_yuv444(means_image_high)
        Y_low, U_low, V_low = encode_rgb_to_yuv444(means_image_low)
        yuv_buffers['means_high'] = (Y_high, U_high, V_high)
        yuv_buffers['means_low'] = (Y_low, U_low, V_low)
    else:
        means_rgb = np.zeros((image_size * image_size, 3), dtype=np.uint8)
        for ch in range(3):
            ch_data = splats['means'][:, ch]
            normalized, min_val, max_val = normalize_channel(ch_data, xyz_bits)
            local_min_max[f'{frame_idx}_means_{ch}_min'] = min_val
            local_min_max[f'{frame_idx}_means_{ch}_max'] = max_val

            padded = np.zeros(image_size * image_size, dtype=np.uint8)
            padded[:len(normalized)] = normalized
            means_rgb[:, ch] = padded

        means_image = means_rgb.reshape((image_size, image_size, 3))
        Y, U, V = encode_rgb_to_yuv444(means_image)
        yuv_buffers['means'] = (Y, U, V)

    
    # ================== 2. opacities（单通道灰度）==================
    data = splats['opacities'].squeeze(-1)
    normalized, min_val, max_val = normalize_channel(data, opacity_bits)
    local_min_max[f'{frame_idx}_opacities_min'] = min_val
    local_min_max[f'{frame_idx}_opacities_max'] = max_val

    dtype = np.uint16 if opacity_bits > 8 else np.uint8
    padded = np.zeros(image_size * image_size, dtype=dtype)
    padded[:len(normalized)] = normalized.astype(dtype)
    opacity_image = padded.reshape((image_size, image_size))

    Y, U, V = encode_gray_to_yuv420(opacity_image, bits=opacity_bits)
    yuv_buffers['opacities'] = (Y, U, V)

    # ================== 3. scales（3通道合并为RGB）==================
    data = splats['scales']
    dtype = np.uint16 if scales_bits > 8 else np.uint8
    scales_rgb = np.zeros((image_size * image_size, 3), dtype=dtype)
    for ch in range(3):
        ch_data = data[:, ch]
        normalized, min_val, max_val = normalize_channel(ch_data, scales_bits)
        local_min_max[f'{frame_idx}_scales_{ch}_min'] = min_val
        local_min_max[f'{frame_idx}_scales_{ch}_max'] = max_val

        padded = np.zeros(image_size * image_size, dtype=dtype)
        padded[:len(normalized)] = normalized.astype(dtype)
        scales_rgb[:, ch] = padded

    scales_image = scales_rgb.reshape((image_size, image_size, 3))
    Y, U, V = encode_rgb_to_yuv444(scales_image)
    yuv_buffers['scales'] = (Y, U, V)

    # ================== 4. sh0（3通道合并为RGB）==================
    dtype = np.uint16 if dc_bits > 8 else np.uint8
    sh0_rgb = np.zeros((image_size * image_size, 3), dtype=dtype)
    data = splats['sh0']
    for ch in range(3):
        ch_data = data[:, ch]
        normalized, min_val, max_val = normalize_channel(ch_data, dc_bits)
        local_min_max[f'{frame_idx}_sh0_{ch}_min'] = min_val
        local_min_max[f'{frame_idx}_sh0_{ch}_max'] = max_val

        padded = np.zeros(image_size * image_size, dtype=dtype)
        padded[:len(normalized)] = normalized.astype(dtype)
        sh0_rgb[:, ch] = padded

    sh0_image = sh0_rgb.reshape((image_size, image_size, 3))
    Y, U, V = encode_rgb_to_yuv444(sh0_image)
    yuv_buffers['sh0'] = (Y, U, V)

    # ================== 5. quats（3通道合并为RGB）==================
    quats_rgba = pack_quaternion_to_rgba(splats['quats'], bits=quats_bits)

    dtype = np.uint16 if quats_bits > 8 else np.uint8
    quats_rgb = np.zeros((image_size * image_size, 3), dtype=dtype)
    for ch in range(3):
        padded = np.zeros(image_size * image_size, dtype=dtype)
        padded[:len(quats_rgba)] = quats_rgba[:, ch]
        quats_rgb[:, ch] = padded

    quats_image = quats_rgb.reshape((image_size, image_size, 3))
    Y, U, V = encode_rgb_to_yuv444(quats_image)
    yuv_buffers['quats'] = (Y, U, V)

    # 记录 quats RGB 的 min/max
    max_val = float((1 << quats_bits) - 1)
    for ch, ch_name in enumerate(['r', 'g', 'b']):
        local_min_max[f'{frame_idx}_quats_{ch_name}_min'] = 0.0
        local_min_max[f'{frame_idx}_quats_{ch_name}_max'] = max_val

    # ================== 6. quats_idx（单通道灰度）==================
    quats_idx = quats_rgba[:, 3]

    padded = np.zeros(image_size * image_size, dtype=dtype)
    padded[:len(quats_idx)] = quats_idx
    quats_idx_image = padded.reshape((image_size, image_size))

    Y, U, V = encode_gray_to_yuv420(quats_idx_image, bits=quats_bits)
    yuv_buffers['quats_idx'] = (Y, U, V)

    local_min_max[f'{frame_idx}_quats_idx_min'] = 0.0
    local_min_max[f'{frame_idx}_quats_idx_max'] = max_val
    
    return image_size, local_min_max, yuv_buffers, frame_idx

def process_frame_worker(ply_path, key_splats, frame_idx, plas_sort_idx, target_vertex_count, group_output_path, relative_frame_idx, use_plas_sort, use_grid_alignment, xyz_bits, dc_bits, sh_rest_bits, scales_bits, opacity_bits, quats_bits, pca_dim, use_morton):
    if relative_frame_idx == 0:
        splats = key_splats
    else:
        splats = read_ply(ply_path)
        splats, image_size = crop_splats_to_target_size(splats, target_vertex_count)
        splats, pca_data, pca_components, pca_mean = preprocess_splats(splats, use_morton=use_morton, pca_dim=pca_dim)

        if use_plas_sort and plas_sort_idx is not None:
            if use_grid_alignment:
                # For other frames, align with key frame
                grid_idx_current, grid_idx_key_aligned = grid_based_alignment(splats, key_splats, grid_size=32)
                splats = {k: v[grid_idx_current] for k, v in splats.items()}
            
            splats = {k: v[plas_sort_idx] for k, v in splats.items()}
            
        if pca_components is not None:
            pca_params_path = os.path.join(group_output_path, 'pca', f'shN_pca_{relative_frame_idx}.npz')
            save_pca_params(pca_params_path, data=pca_data, components=pca_components, mean=pca_mean, precision_bits=sh_rest_bits)
    
    group_output_yuv_path = os.path.join(group_output_path, 'yuv')
    os.makedirs(group_output_yuv_path, exist_ok=True)
    image_size, local_min_max, yuv_buffers, frame_idx = compute_frame_data(splats, frame_idx, xyz_bits, dc_bits, sh_rest_bits, scales_bits, opacity_bits, quats_bits, pca_dim)
    return {
        'image_size': image_size,
        'min_max': local_min_max,
        'yuv_buffers': yuv_buffers,
        'frame_idx': frame_idx
    }


# ====================== 压缩器类 ======================

class Ckpt2ImageCodec:
    """
    SOGS + VBP 压缩器 - 合并通道版本

    关键改进：
    1. 3通道属性合并为 RGB 图像
    2. 使用 YUV444 格式（无色度下采样）
    3. 减少视频文件数量
    """

    def __init__(self, output_folder, xyz_bits=16, dc_bits=8, sh_rest_bits=4, scales_bits=8, opacity_bits=8, quats_bits=8, pca_dim=12, group_size=20, use_morton=False, improvement_break=1e-5, max_workers=8, sort_seed=0, plas_verbose=True):
        self.output_folder = output_folder
        self.xyz_bits = xyz_bits
        self.dc_bits = dc_bits
        self.sh_rest_bits = sh_rest_bits
        self.scales_bits = scales_bits
        self.opacity_bits = opacity_bits
        self.quats_bits = quats_bits
        self.pca_dim = pca_dim
        self.group_size = group_size

        self.use_morton = use_morton
        self.improvement_break = improvement_break
        self.sort_seed = sort_seed
        self.plas_verbose = plas_verbose
        os.makedirs(output_folder, exist_ok=True)

        self.min_max_json = {}
        self.group_info_json = {}
        self.max_workers = max_workers

    def process_group(self, ply_files, group_idx, frame_start, use_plas_sort=True, use_morton=False, use_grid_alignment=True):
        target_vertex_count = find_mini_vertex_count(ply_files)
        """处理一组帧"""
        group_output_path = os.path.join(self.output_folder, f'group{group_idx}')
        os.makedirs(group_output_path, exist_ok=True)

        sorting_indices = {}

        if len(ply_files) == 0:
            return

        # 加载并预处理关键帧
        key_splats = read_ply(ply_files[0])
        key_splats, image_size = crop_splats_to_target_size(key_splats, target_vertex_count)
        key_splats, pca_data, pca_components, pca_mean = preprocess_splats(key_splats, use_morton=use_morton, pca_dim=self.pca_dim)    
        if pca_components is not None:
            os.makedirs(os.path.join(group_output_path, 'pca'), exist_ok=True)
            pca_params_path = os.path.join(group_output_path, 'pca', f'shN_pca_0.npz')
            save_pca_params(pca_params_path, data=pca_data, components=pca_components, mean=pca_mean, precision_bits=self.sh_rest_bits)

        # 计算关键帧的排序索引
        st = time.time()
        plas_sort_idx = compute_plas_sort_idx(
            key_splats,
            improvement_break=self.improvement_break,
            seed=self.sort_seed,
            verbose=self.plas_verbose,
        )
        logging.info(f"Group {group_idx}: PLAS(2D) 排序索引已计算, 用时 {time.time() - st:.2f} 秒")
            
        key_splats = {k: v[plas_sort_idx] for k, v in key_splats.items()}
        sorting_indices['full_sort_idx'] = plas_sort_idx

        # 处理所有帧
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = []
            all_result = {}
            for i, ply_path in enumerate(ply_files):
                frame_idx = frame_start + i
                
                future = executor.submit(
                    process_frame_worker,
                    ply_path,
                    key_splats,
                    frame_idx,
                    plas_sort_idx,
                    target_vertex_count,
                    group_output_path,
                    i,
                    use_plas_sort,
                    use_grid_alignment,
                    self.xyz_bits,
                    self.dc_bits,
                    self.sh_rest_bits,
                    self.scales_bits,
                    self.opacity_bits,
                    self.quats_bits,
                    self.pca_dim,
                    self.use_morton
                )
                futures.append(future)
            
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"Group {group_idx}"):
                result = future.result()
                self.min_max_json.update(result['min_max'])
                all_result.update({result['frame_idx']: result['yuv_buffers']})
            
            # write all YUV buffers to files
            os.makedirs(os.path.join(group_output_path, 'yuv'), exist_ok=True)
            for frame_idx, yuv_buffers in sorted(all_result.items()):
                for attr_name, (Y, U, V) in yuv_buffers.items():
                    yuv_path = os.path.join(group_output_path, 'yuv', f'group{group_idx}_{attr_name}.yuv')
                    if frame_idx == 0:
                        open(yuv_path, 'wb').close()
                    append_yuv_frame(yuv_path, Y, U, V)

        logging.info(f"Group {group_idx}: 处理所有帧用时 {time.time() - st:.2f} 秒")
        
        # 保存元数据
        write_yuv_metadata(
            key_splats.keys(),
            self.xyz_bits,
            self.dc_bits,
            self.sh_rest_bits,
            self.scales_bits,
            self.opacity_bits,
            self.quats_bits,
            self.pca_dim,
            image_size,
            self.group_size,
            use_pca=self.pca_dim>0,
            save_pca_params_path=os.path.join(group_output_path, 'pca'),
            save_path=os.path.join(group_output_path, "yuv", 'metadata.json')
        )
        
        self.group_info_json[str(group_idx)] = {
            'frame_index': [0, len(ply_files) - 1],
            'name_index': [frame_start, frame_start + len(ply_files) - 1],
            'image_size': image_size,
            'pca_path': os.path.join(group_output_path, 'pca')
        }

    def save_metadata(self):
        """保存全局元数据"""
        with open(os.path.join(self.output_folder, 'min_max.json'), 'w') as f:
            json.dump(self.min_max_json, f, indent=2)

        with open(os.path.join(self.output_folder, 'group_info.json'), 'w') as f:
            json.dump(self.group_info_json, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="SOGS + VBP 整合压缩（合并通道版本）")
    parser.add_argument("-s", "--source", type=str,
                        default="data/mv-motion/p2_guitar")
                        # default="data/lhm/boxing1")
    parser.add_argument("-o", "--output", type=str,
                        default="output/mv-motion/p2_guitar/feature_image")
                        # default="output/lhm/boxing1/feature_image")
    parser.add_argument("--frame_start", type=int, default=0)
    parser.add_argument("--frame_end", type=int, default=19)
    parser.add_argument("--group_size", type=int, default=20)
    parser.add_argument("--bits", type=int, default=8, help="属性位深度（4-8）")
    parser.add_argument("--xyz_bits", type=int, default=16, help="坐标位深度（16）")
    parser.add_argument("--sh_bits", type=int, default=4, help="SH位深度（4）")
    parser.add_argument("--quats_bits", type=int, default=8, help="四元数位深度")
    parser.add_argument("--pca_dim", type=int, default=12, help="PCA降维维度（0表示不降维）")
    parser.add_argument("--no_sort", action='store_true', help="禁用排序")
    parser.add_argument("--sort_method", type=str, default="plas", choices=["plas","morton","none"], help="排序方法：plas=PNG同款2D平滑，morton=1D排序，none=不排序")
    parser.add_argument("--improvement_break", type=float, default=1e-4, help="PLAS停止阈值（越小越精细但更慢）")
    parser.add_argument("--max_workers", type=int, help="最大并行工作线程数")
    parser.add_argument("--sort_seed", type=int, default=0, help="PLAS随机打乱的种子（保证可复现）")
    parser.add_argument("--plas_verbose", action="store_true", help="打印PLAS详细日志（很慢）")
    parser.add_argument("--log_level", type=str, default="INFO")
    

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    if not args.max_workers:
        args.max_workers = min(os.cpu_count(), args.group_size)
    print(f"设置最大并行工作线程数为 {args.max_workers}")

    compressor = Ckpt2ImageCodec(
        args.output,
        xyz_bits=args.xyz_bits,
        dc_bits=args.dc_bits,
        sh_rest_bits= args.sh_rest_bits,
        scales_bits=args.scales_bits,
        opacity_bits=args.opacity_bits,
        quats_bits=args.quats_bits,
        group_size=args.group_size,
        pca_dim=args.pca_dim,
        sort_method=('none' if args.no_sort else args.sort_method),
        improvement_break=args.improvement_break,
        max_workers=args.max_workers,
        sort_seed=args.sort_seed,
        plas_verbose=args.plas_verbose,
    )

    # 收集PLY文件
    ply_files = []
    for frame in range(args.frame_start, args.frame_end + 1):
        ply_path = os.path.join(args.source, "ply", f"{frame:05d}.ply")
        if os.path.exists(ply_path):
            ply_files.append(ply_path)

    logging.info(f"找到 {len(ply_files)} 个PLY文件")

    # 分组处理
    group_num = (len(ply_files) + args.group_size - 1) // args.group_size
    for group_idx in range(group_num):
        start_idx = group_idx * args.group_size
        end_idx = min((group_idx + 1) * args.group_size, len(ply_files))
        group_files = ply_files[start_idx:end_idx]

        frame_start = args.frame_start + start_idx
        compressor.process_group(
            group_files, group_idx, frame_start, use_plas_sort=not args.no_sort
        )

    compressor.save_metadata()
    logging.info("★ 压缩完成！★")


if __name__ == "__main__":
    import cProfile
    import pstats
    
    profiler = cProfile.Profile()
    profiler.enable()
    main()
    profiler.disable()

    stats = pstats.Stats(profiler).strip_dirs()
    stats.sort_stats("cumulative").print_stats(25)
    stats.sort_stats("tottime").print_stats(25)
