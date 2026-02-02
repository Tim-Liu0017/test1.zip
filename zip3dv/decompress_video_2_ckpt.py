import os
import numpy as np
import json
import cv2
import subprocess
import argparse
import tempfile
import logging
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

from utils.codec_utils import pca_recover, load_pca_params

# ================== YUV 解码函数 ======================

def get_bytes_per_sample(pix_fmt):
    if '10' in pix_fmt or '12' in pix_fmt or '16' in pix_fmt:
        return 2
    return 1

def read_yuv444_frame(f, W, H, bytes_per_sample=1):
    """读取 YUV444 帧"""
    y_bytes = W * H * bytes_per_sample
    dtype = np.uint16 if bytes_per_sample == 2 else np.uint8
    
    y = f.read(y_bytes)
    if len(y) < y_bytes:
        return None
    u = f.read(y_bytes)  # YUV444: U 和 V 与 Y 相同大小
    if len(u) < y_bytes:
        return None
    v = f.read(y_bytes)
    if len(v) < y_bytes:
        return None
    
    Y = np.frombuffer(y, dtype=dtype).reshape((H, W))
    U = np.frombuffer(u, dtype=dtype).reshape((H, W))
    V = np.frombuffer(v, dtype=dtype).reshape((H, W))
    
    return Y, U, V


def read_yuv420_frame(f, W, H, bytes_per_sample=1):
    """读取 YUV420 帧"""
    y_bytes = W * H * bytes_per_sample
    uv_bytes = (W // 2) * (H // 2) * bytes_per_sample
    dtype = np.uint16 if bytes_per_sample == 2 else np.uint8
    
    y = f.read(y_bytes)
    if len(y) < y_bytes:
        return None
    u = f.read(uv_bytes)
    if len(u) < uv_bytes:
        return None
    v = f.read(uv_bytes)
    if len(v) < uv_bytes:
        return None
    
    Y = np.frombuffer(y, dtype=dtype).reshape((H, W))
    U = np.frombuffer(u, dtype=dtype).reshape((H // 2, W // 2))
    V = np.frombuffer(v, dtype=dtype).reshape((H // 2, W // 2))
    
    return Y, U, V


def decode_yuv444_to_rgb(Y, U, V):
    """
    YUV444 → RGB
    
    因为编码时我们直接将 R→Y, G→U, B→V
    所以解码时直接逆向即可
    """
    rgb = np.stack([Y, U, V], axis=-1)  # H×W×3
    return rgb


def decode_yuv420_to_gray(Y):
    """YUV420 → 灰度（只取 Y 通道）"""
    return Y


def decode_yuv_frames(yuv_path, width, height, num_frames, pix_fmt='yuv444p'):
    """批量解码 YUV 帧"""
    frames_data = []
    bytes_per_sample = get_bytes_per_sample(pix_fmt)
    
    with open(yuv_path, 'rb') as f:
        for _ in range(num_frames):
            if '444' in pix_fmt:
                YUV = read_yuv444_frame(f, width, height, bytes_per_sample)
                if YUV is None:
                    break
                Y, U, V = YUV
                frame = decode_yuv444_to_rgb(Y, U, V)  # H×W×3
            else:  # yuv420
                YUV = read_yuv420_frame(f, width, height, bytes_per_sample)
                if YUV is None:
                    break
                Y, U, V = YUV
                frame = decode_yuv420_to_gray(Y)  # H×W
            
            frames_data.append(frame)
    
    return frames_data


def morton2d_pixel_order(image_size: int) -> np.ndarray:
    """生成 2D Morton(Z-order) 像素访问顺序（row-major flat index 的排列）。"""
    H = W = int(image_size)
    ys, xs = np.divmod(np.arange(H * W, dtype=np.uint32), W)

    def part1by1(n: np.ndarray) -> np.ndarray:
        n = n.astype(np.uint32)
        n &= 0x0000FFFF
        n = (n | (n << 8)) & 0x00FF00FF
        n = (n | (n << 4)) & 0x0F0F0F0F
        n = (n | (n << 2)) & 0x33333333
        n = (n | (n << 1)) & 0x55555555
        return n

    morton = part1by1(xs) | (part1by1(ys) << 1)
    return np.argsort(morton, kind='stable').astype(np.int64)

def get_pixel_order(image_size: int, layout: str):
    """layout: 'rowmajor' or 'morton2d'"""
    if layout == 'morton2d':
        return morton2d_pixel_order(image_size)
    return None

def decode_mp4_to_yuv(mp4_path, yuv_path, pix_fmt='yuv444p'):
    """将 MP4 解码为 YUV"""
    cmd = [
        "ffmpeg", "-y", "-i", mp4_path,
        "-f", "rawvideo", "-pix_fmt", pix_fmt,
        yuv_path
    ]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ====================== 逆变换函数 ======================

def denormalize(data, min_val, max_val, bits):
    """反归一化"""
    max_quant = 2 ** bits - 1
    return data.astype(np.float32) / max_quant * (max_val - min_val) + min_val


def inverse_sigmoid(x):
    """sigmoid 的逆变换（logit 函数）"""
    epsilon = 1e-7
    x = np.clip(x, epsilon, 1 - epsilon)
    return np.log(x / (1 - x))


def inverse_exp(x):
    """exp 的逆变换（log 函数）"""
    epsilon = 1e-7
    x = np.clip(x, epsilon, None)
    return np.log(x)


def unpack_quaternion_from_rgb_idx(rgb, idx, bits=8):
    """
    从 RGB + idx 解包四元数
    
    参数：
        rgb: N×3 的 RGB 值（uint8 或 uint16）
        idx: N 的索引值（对应 0-3）
    返回：
        quats: N×4 的四元数
    """
    max_quant = (1 << bits) - 1
    rgb_float = rgb.astype(np.float32) / max_quant
    
    offset = max_quant - 3.0
    max_idx = np.clip(np.round(idx.astype(np.float32) - offset), 0, 3).astype(int)
    
    small = (rgb_float - 0.5) * 2.0 / np.sqrt(2.0)
    
    n = len(rgb)
    q = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        idx_i = max_idx[i]
        dims = [j for j in range(4) if j != idx_i]
        q[i, dims] = small[i]
        sum_sq = np.sum(small[i] ** 2)
        q[i, idx_i] = np.sqrt(max(0.0, 1.0 - sum_sq))
    
    # 归一化
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    neg_mask = q[:, 3] < 0
    q[neg_mask] *= -1
    
    return q


def save_ply(data, output_file, sh_degree=0):
    """保存 PLY 文件"""
    n, k = data.shape
    
    attribute_names = ['x', 'y', 'z']
    for i in range(3):
        attribute_names.append(f'f_dc_{i}')
    
    sh_N = 3 * (sh_degree + 1) ** 2
    f_rest_num = sh_N - 3
    for i in range(f_rest_num):
        attribute_names.append(f'f_rest_{i}')
    
    attribute_names.append('opacity')
    for i in range(3):
        attribute_names.append(f'scale_{i}')
    for i in range(4):
        attribute_names.append(f'rot_{i}')
    
    with open(output_file, 'wb') as ply_file:
        ply_file.write(b"ply\n")
        ply_file.write(b"format binary_little_endian 1.0\n")
        ply_file.write(f"element vertex {n}\n".encode())
        
        for attr_name in attribute_names:
            ply_file.write(f"property float {attr_name}\n".encode())
        
        ply_file.write(b"end_header\n")
        
        for i in range(n):
            vertex_data = data[i].astype(np.float32).tobytes()
            ply_file.write(vertex_data)


def decompress_single_frame(group_info, frame_in_group, frame_idx, decoded_data, metadata, min_max_info, sh_degree, output_path):
    pixel_order = None

    num_points = min_max_info[f'{frame_idx}_num']
    
    # 初始化输出数据
    # 格式: xyz(3) + f_dc(3) + shN (sh_num) opacity(1) + scale(3) + rot(4) = 14  + sh_num
    sh_rest_num = 3 * ((sh_degree + 1) ** 2 - 1)
    output_data = np.zeros((num_points, 14 + sh_rest_num), dtype=np.float32)
    
    # ================== 1. 解压 means（从 RGB 拆分 3 通道）==================
    # >8bits xyz
    if 'means_low' in decoded_data and 'means_high' in decoded_data:
        means_rgb_high = decoded_data['means_high'][frame_in_group]  # H×W×3
        means_rgb_low = decoded_data['means_low'][frame_in_group]  # H×W×3
        bits = metadata['means_low'].get('bits', 8) + metadata['means_high'].get('bits', 8)
        # Use int64 to prevent overflow if total bits > 16
        means_rgb = (means_rgb_high.astype(np.int64) << metadata['means_low'].get('bits', 8)) | means_rgb_low.astype(np.int64)
        means_flat = means_rgb.reshape(-1, 3)
        
        for ch in range(3):
            ch_data = means_flat[:num_points, ch] if pixel_order is None else means_flat[pixel_order[:num_points], ch]
            min_val = min_max_info.get(f'{frame_idx}_means_{ch}_min', 0)
            max_val = min_max_info.get(f'{frame_idx}_means_{ch}_max', 1)
            output_data[:, ch] = denormalize(ch_data, min_val, max_val, bits)
    
    # 8bits xyz
    if 'means' in decoded_data:
        means_rgb = decoded_data['means'][frame_in_group]  # H×W×3
        bits = metadata['means'].get('bits', 8)
        means_flat = means_rgb.reshape(-1, 3)
        
        for ch in range(3):
            ch_data = means_flat[:num_points, ch] if pixel_order is None else means_flat[pixel_order[:num_points], ch]
            min_val = min_max_info.get(f'{frame_idx}_means_{ch}_min', 0)
            max_val = min_max_info.get(f'{frame_idx}_means_{ch}_max', 1)
            output_data[:, ch] = denormalize(ch_data, min_val, max_val, bits)
    
    
    # ================== 2. 解压 sh0（从 RGB 拆分 3 通道）==================
    if 'sh0' in decoded_data:
        sh0_rgb = decoded_data['sh0'][frame_in_group]  # H×W×3
        bits = metadata['sh0'].get('bits', 8)
        sh0_flat = sh0_rgb.reshape(-1, 3)
        
        for ch in range(3):
            ch_data = sh0_flat[:num_points, ch] if pixel_order is None else sh0_flat[pixel_order[:num_points], ch]
            min_val = min_max_info.get(f'{frame_idx}_sh0_{ch}_min', -3)
            max_val = min_max_info.get(f'{frame_idx}_sh0_{ch}_max', 3)
            output_data[:, 3 + ch] = denormalize(ch_data, min_val, max_val, bits)
    
    # ================== 3. 解压 opacities（灰度）==================
    if 'opacities' in decoded_data:
        opacity_gray = decoded_data['opacities'][frame_in_group]  # H×W
        bits = metadata['opacities'].get('bits', 8)
        opacity_flat = opacity_gray.reshape(-1)
        
        ch_data = opacity_flat[:num_points] if pixel_order is None else opacity_flat[pixel_order[:num_points]]
        min_val = min_max_info.get(f'{frame_idx}_opacities_min', 0)
        max_val = min_max_info.get(f'{frame_idx}_opacities_max', 1)
        
        opacity_activated = denormalize(ch_data, min_val, max_val, bits)
        output_data[:, sh_rest_num + 6] = inverse_sigmoid(opacity_activated)
    
    # ================== 4. 解压 scales（从 RGB 拆分 3 通道）==================
    if 'scales' in decoded_data:
        scales_rgb = decoded_data['scales'][frame_in_group]  # H×W×3
        bits = metadata['scales'].get('bits', 8)
        scales_flat = scales_rgb.reshape(-1, 3)
        
        for ch in range(3):
            ch_data = scales_flat[:num_points, ch] if pixel_order is None else scales_flat[pixel_order[:num_points], ch]
            min_val = min_max_info.get(f'{frame_idx}_scales_{ch}_min', -10)
            max_val = min_max_info.get(f'{frame_idx}_scales_{ch}_max', 1)
            
            scale_activated = denormalize(ch_data, min_val, max_val, bits)
            output_data[:, sh_rest_num + 7 + ch] = inverse_exp(scale_activated)
    
    # ================== 5. 解压 quats（从 RGB + idx）==================
    if 'quats' in decoded_data and 'quats_idx' in decoded_data:
        quats_rgb = decoded_data['quats'][frame_in_group]  # H×W×3
        quats_idx_gray = decoded_data['quats_idx'][frame_in_group]  # H×W
        
        quats_rgb_flat_all = quats_rgb.reshape(-1, 3)
        quats_idx_flat_all = quats_idx_gray.reshape(-1)
        if pixel_order is None:
            quats_rgb_flat = quats_rgb_flat_all[:num_points]
            quats_idx_flat = quats_idx_flat_all[:num_points]
        else:
            idx = pixel_order[:num_points]
            quats_rgb_flat = quats_rgb_flat_all[idx]
            quats_idx_flat = quats_idx_flat_all[idx]
        
        quats_data = unpack_quaternion_from_rgb_idx(quats_rgb_flat, quats_idx_flat, bits=metadata['quats'].get('bits', 8))
        output_data[:, sh_rest_num + 10: sh_rest_num + 14] = quats_data
    
    if 'pca' in metadata:
        pca_params_path = metadata['pca']['params_save_path']
        frame_pca_params_path = os.path.join(pca_params_path, f"shN_pca_{frame_idx}.npz")
        if not os.path.exists(frame_pca_params_path):
            raise Exception(f"shN data for frame {frame_idx} not found in decoded data")
        pca_data, pca_components, pca_mean = load_pca_params(frame_pca_params_path)
        f_rest_recovered = pca_recover(pca_data, pca_components, pca_mean)
        assert f_rest_recovered.shape[1] == sh_rest_num, "Recovered SH num mismatch"
        output_data[:, 3 + 3:3 + 3 + sh_rest_num] = f_rest_recovered
        
    # 保存 PLY
    output_file = os.path.join(output_path, f"{frame_idx:05d}.ply")
    save_ply(output_data, output_file, sh_degree=sh_degree)
    # logging.info(f"Saved: {output_file} ({num_points} points)")
    

# ====================== 解压缩器类 ======================

class SOGSVBPDecompressorMerged:
    """SOGS + VBP 解压缩器 - 合并通道版本"""
    
    def __init__(self, input_path, output_path, sh_degree=0):
        self.input_path = input_path
        self.output_path = output_path
        self.sh_degree = sh_degree
        
        os.makedirs(output_path, exist_ok=True)
        
        # 加载全局元数据
        with open(os.path.join(input_path, 'min_max.json'), 'r') as f:
            self.min_max_info = json.load(f)
        
        with open(os.path.join(input_path, 'group_info.json'), 'r') as f:
            self.group_info = json.load(f)
    
    def decompress_group(self, group_idx):
        """解压单个组"""
        group_path = os.path.join(self.input_path, f"group{group_idx}")
        
        # 加载组元数据
        metadata_path = os.path.join(group_path, "metadata.json")
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # 解码所有视频
        decoded_data = {}
        for attr_name, attr_info in metadata.items():
            if 'pca' in attr_name:
                params_save_path = attr_info['params_save_path']
                shN_data = {}
                for i in os.listdir(params_save_path):
                    frame_idx = int(i.split('_')[-1].split('.')[0])
                    pca_data, pca_components, pca_mean = load_pca_params(os.path.join(params_save_path, i))
                    shN_data[frame_idx] = pca_recover(pca_data, pca_components, pca_mean)
                decoded_data['shN'] = shN_data
                continue
            
            mp4_path = os.path.join(group_path, f"{attr_name}.mp4")
            if not os.path.exists(mp4_path):
                logging.warning(f"MP4 file not found: {mp4_path}")
                continue
            
            W = attr_info['width']
            H = attr_info['height']
            pix_fmt = attr_info.get('pix_fmt', 'yuv420p')
            num_frames = attr_info.get('frames', 20)
            
            # 解码 MP4 到 YUV
            with tempfile.NamedTemporaryFile(suffix='.yuv', delete=False) as tmp_yuv:
                tmp_yuv_path = tmp_yuv.name
            
            try:
                decode_mp4_to_yuv(mp4_path, tmp_yuv_path, pix_fmt)
                frames = decode_yuv_frames(tmp_yuv_path, W, H, num_frames, pix_fmt)
                decoded_data[attr_name] = frames
            finally:
                if os.path.exists(tmp_yuv_path):
                    os.remove(tmp_yuv_path)
        
        if 'shN' in decoded_data and self.sh_degree == 0:
            raise Exception("shN data found but sh_degree is 0")
        
        group_info = self.group_info[str(group_idx)]
        group_size = group_info['name_index'][1] - group_info['name_index'][0] + 1
        with ProcessPoolExecutor(max_workers=group_size) as executor:
            futures = []
            frame_start = group_info['name_index'][0]
            frame_end = group_info['name_index'][1]
            for frame_in_group, frame_idx in enumerate(range(frame_start, frame_end + 1)):
                futures.append(executor.submit(
                    decompress_single_frame,
                    group_info,
                    frame_in_group,
                    frame_idx,
                    decoded_data,
                    metadata,
                    self.min_max_info,
                    self.sh_degree,
                    self.output_path
                ))
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"Decompressing group {group_idx}"):
                future.result()

        
        
    def decompress_all(self):
        """解压所有组"""
        for group_idx in self.group_info.keys():
            logging.info(f"Decompressing group {group_idx}...")
            self.decompress_group(int(group_idx))


def main():
    parser = argparse.ArgumentParser(description="SOGS + VBP 解压缩（合并通道版本）")
    parser.add_argument("-i", "--input", type=str, 
                        default="output/mv-motion/p2_guitar/feature_video")
                        # default="output/lhm/boxing1/feature_video")
    parser.add_argument("-o", "--output", type=str, 
                        default="output/mv-motion/p2_guitar/decompressed_ply")
                        # default="output/lhm/boxing1/feature_video-decompress")
    parser.add_argument("--sh_degree", type=int, default=3, help="球谐函数阶数")
    parser.add_argument("--log_level", type=str, default="INFO")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    decompressor = SOGSVBPDecompressorMerged(
        args.input,
        args.output,
        sh_degree=args.sh_degree
    )
    
    decompressor.decompress_all()
    logging.info("★ 解压缩完成！★")


if __name__ == "__main__":
    main()
