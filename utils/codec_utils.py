
import os
import os.path as osp
import numpy as np
from plyfile import PlyData
import json
import time

import math
import torch
from PIL import Image

# from tmp.MiniPLAS import sort_with_MiniPLAS
from plas import sort_with_plas



def normalize_channel(data, bits):
    """归一化单通道数据"""
    min_val = np.min(data)
    max_val = np.max(data)
    if max_val - min_val < 1e-8:
        max_val = min_val + 1e-8
    normalized = (data - min_val) / (max_val - min_val) * (2 ** bits - 1)
    
    if bits <= 8:
        dtype = np.uint8
    elif bits <= 16:
        dtype = np.uint16
    elif bits <= 32:
        dtype = np.uint32
    else:
        dtype = np.uint64

    return normalized.round().astype(dtype), float(min_val), float(max_val)


def pack_bits(arr, bits):
    """
    Pack an integer array into bytes using specified number of bits per value.
    Supports only bits that are divisors of 8 (1, 2, 4).
    Target values should be in range [0, 2^bits - 1].
    """
    if bits not in [1, 2, 4]:
        if bits == 8: return arr.astype(np.uint8)
        raise ValueError("pack_bits currently only supports 1, 2, or 4 bits.")
        
    vals_per_byte = 8 // bits
    flat = arr.flatten().astype(np.uint8)
    
    # Pad to multiple of vals_per_byte
    remainder = len(flat) % vals_per_byte
    if remainder != 0:
        flat = np.append(flat, np.zeros(vals_per_byte - remainder, dtype=np.uint8))
        
    packed = np.zeros(len(flat) // vals_per_byte, dtype=np.uint8)
    for i in range(vals_per_byte):
        # Shift each value to its position in the byte
        # Example for 4 bits: i=0 shifts 4, i=1 shifts 0
        shift = (vals_per_byte - 1 - i) * bits
        packed |= (flat[i::vals_per_byte] & ((1 << bits) - 1)) << shift
        
    return packed


def unpack_bits(packed_arr, bits, original_shape):
    """
    Unpack bits from a byte array back into an integer array.
    """
    if bits not in [1, 2, 4]:
        if bits == 8: return packed_arr.reshape(original_shape).astype(np.uint8)
        raise ValueError("unpack_bits currently only supports 1, 2, or 4 bits.")
        
    vals_per_byte = 8 // bits
    num_vals = len(packed_arr) * vals_per_byte
    unpacked = np.zeros(num_vals, dtype=np.uint8)
    
    mask = (1 << bits) - 1
    for i in range(vals_per_byte):
        shift = (vals_per_byte - 1 - i) * bits
        unpacked[i::vals_per_byte] = (packed_arr >> shift) & mask
        
    # Remove padding by slicing to expected size
    total_elements = np.prod(original_shape)
    return unpacked[:total_elements].reshape(original_shape)


# ====================== YUV 编码函数 ======================

def encode_rgb_to_yuv444(rgb_image):
    """
    将 RGB 图像编码为 YUV444 格式（无色度下采样）

    YUV444：每个像素都有完整的 Y、U、V 分量，无信息损失

    参数：
        rgb_image: H×W×3 的 RGB 图像（uint8 或 uint16）
    返回：
        Y, U, V: 三个 H×W 的通道（uint8 或 uint16）
    """
    H, W = rgb_image.shape[:2]

    # RGB → YUV 转换矩阵（BT.601 标准）
    # 这里使用简单的直接映射，将 RGB 作为 YUV 存储
    # 因为我们的数据不是真正的颜色，而是 3 个独立通道
    # 所以直接将 R→Y, G→U, B→V
    dtype = rgb_image.dtype
    Y = rgb_image[:, :, 0].astype(dtype)  # R → Y
    U = rgb_image[:, :, 1].astype(dtype)  # G → U
    V = rgb_image[:, :, 2].astype(dtype)  # B → V

    return Y, U, V


def encode_gray_to_yuv420(gray_image, bits=8):
    """
    将灰度图像编码为 YUV420 格式（UV 为中性值）

    参数：
        gray_image: H×W 的灰度图像（uint8 或 uint16）
        bits: 位深度，用于确定中性值
    返回：
        Y, U, V: Y 为 H×W，U/V 为 H/2×W/2（uint8 或 uint16）
    """
    H, W = gray_image.shape
    dtype = gray_image.dtype
    
    Y = gray_image.astype(dtype)
    
    # 计算中性值
    neutral_val = 1 << (bits - 1)
    
    U = np.full((H // 2, W // 2), neutral_val, dtype=dtype)
    V = np.full((H // 2, W // 2), neutral_val, dtype=dtype)
    return Y, U, V


def append_yuv_frame(yuv_path, Y, U, V):
    """追加写入 YUV 帧"""
    with open(yuv_path, 'ab') as f:
        f.write(Y.tobytes())
        f.write(U.tobytes())
        f.write(V.tobytes())


def pack_quaternion_to_rgba(quats, bits=8):
    """四元数打包为RGBA"""
    abs_q = np.abs(quats)
    max_idx = np.argmax(abs_q, axis=-1)

    max_vals = np.take_along_axis(quats, max_idx[..., np.newaxis], axis=-1).squeeze(-1)
    sign = np.sign(max_vals)
    sign[sign == 0] = 1
    q_signed = quats * sign[..., np.newaxis]

    max_quant = (1 << bits) - 1
    if bits <= 8:
        dtype = np.uint8
    elif bits <= 16:
        dtype = np.uint16
    else:
        dtype = np.uint32

    rgba = np.zeros((quats.shape[0], 4), dtype=np.float32)
    for i in range(quats.shape[0]):
        idx = max_idx[i]
        dims = [j for j in range(4) if j != idx]
        small = q_signed[i, dims] * np.sqrt(2.0)
        rgba[i, :3] = small * 0.5 + 0.5
        rgba[i, 3] = (max_quant - 3.0 + idx) / max_quant

    return (rgba * max_quant).round().astype(dtype)

# ====================== 排序相关函数 ======================

def morton_sort_xyz(xyz):
    """莫顿码排序"""
    def part1by2(n):
        n = n.astype(np.uint64)
        n &= 0x1fffff
        n = (n | (n << 32)) & 0x1f00000000ffff
        n = (n | (n << 16)) & 0x1f0000ff0000ff
        n = (n | (n << 8))  & 0x100f00f00f00f00f
        n = (n | (n << 4))  & 0x10c30c30c30c30c3
        n = (n | (n << 2))  & 0x1249249249249249
        return n

    xyz_np = xyz if isinstance(xyz, np.ndarray) else xyz
    xyz_min = np.min(xyz_np, axis=0)
    xyz_max = np.max(xyz_np, axis=0)
    norm_xyz = (xyz_np - xyz_min) / (xyz_max - xyz_min + 1e-8)
    norm_xyz = np.clip(norm_xyz, 0, 1)

    xyz_int = (norm_xyz * ((1 << 21) - 1)).astype(np.uint32)
    morton_codes = part1by2(xyz_int[:, 0]) | (part1by2(xyz_int[:, 1]) << 1) | (part1by2(xyz_int[:, 2]) << 2)

    return np.argsort(morton_codes)


def compute_plas_sort_idx(
    splats: dict,
    improvement_break: float = 1e-5,
    seed: int = 0,
    verbose: bool = True,
):
    """Compute a *2D-smooth* ordering index using the same PLAS logic as the PNG SOGS pipeline.

    It concatenates all parameters (except shN) per splat, reshapes to an (S,S,dim) grid,
    and runs sort_with_plas on the (dim,S,S) tensor. The returned index is a 1D permutation
    you can apply to every per-splat attribute.
    """
    if sort_with_plas is None:
        raise RuntimeError("plas.sort_with_plas is not available. Please ensure `plas` is installed/importable.")

    n = len(splats["means"])
    s = int(round(math.sqrt(n)))
    if s * s != n:
        raise ValueError(f"PLAS requires a perfect square number of splats. Got n={n} (sqrt~{math.sqrt(n):.3f}).")

    sort_keys = [k for k in splats.keys() if k != "shN"]

    # build [N, D] float32 matrix
    mats = []
    for k in sort_keys:
        v = splats[k]
        v = np.asarray(v)
        if v.ndim == 1:
            v = v[:, None]
        mats.append(v.reshape(n, -1))
    params = np.concatenate(mats, axis=1).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = torch.from_numpy(params).to(device)

    # deterministic shuffle like the reference pipeline (but with a fixed seed for reproducibility)
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    shuffled = torch.randperm(t.shape[0], generator=g, device=device)
    t = t[shuffled]

    grid = t.reshape((s, s, -1))  # (S,S,D)

    # PLAS expects (D,S,S)
    _, sorted_idx = sort_with_plas(
        grid.permute(2, 0, 1),
        improvement_break=float(improvement_break),
        verbose=bool(verbose),
    )
    sorted_idx = sorted_idx.squeeze().flatten()

    final_idx = shuffled[sorted_idx].detach().cpu().numpy().astype(np.int64)
    return final_idx


def compute_plas_sort_idx_mini(
    splats: dict,
    target,
    improvement_break: float = 1e-5,
    mini_PLAS_block_size=4,
    radius_update_ratio=0.6,
    seed: int = 0,
    verbose: bool = True,
):
    """Compute a *2D-smooth* ordering index using the same PLAS logic as the PNG SOGS pipeline.

    It concatenates all parameters (except shN) per splat, reshapes to an (S,S,dim) grid,
    and runs sort_with_plas on the (dim,S,S) tensor. The returned index is a 1D permutation
    you can apply to every per-splat attribute.
    """

    n_gs = len(splats["means"])
    n_sidelen = int(round(math.sqrt(n_gs)))
    if n_sidelen**2 != n_gs:
        raise ValueError(f"PLAS requires a perfect square number of splats. Got n={n_gs} (sqrt~{math.sqrt(n_gs):.3f}).")
    
    splats_tensor = {}
    device='cuda' if torch.cuda.is_available() else 'cpu'
    for k in splats.keys():
        splats_tensor[k] = torch.from_numpy(splats[k]).to(device)

    sort_keys = [k for k in splats.keys()]

    params_to_sort = torch.cat([splats_tensor[k].reshape(n_gs, -1) for k in sort_keys], dim=-1)
    grid = params_to_sort.reshape((n_sidelen, n_sidelen, -1))  # (S,S,D)
    
    if target:
        target_params = torch.cat([target[k].reshape(n_gs, -1) for k in sort_keys], dim=-1)
        target_grid = target_params.reshape((n_sidelen, n_sidelen, -1))  # (S,S,D)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # deterministic shuffle like the reference pipeline (but with a fixed seed for reproducibility)
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    # shuffled = torch.randperm(params_to_sort.shape[0], generator=g, device=device)
    # params_to_sort = params_to_sort[shuffled]


    # PLAS expects (D,S,S)
    _, sorted_idx = sort_with_MiniPLAS(
        grid.permute(2, 0, 1),
        target=target_grid.permute(2, 0, 1) if target else None,
        min_block_size=mini_PLAS_block_size,
        # radius_update_ratio = radius_update_ratio if target else 0.95,
        radius_update_ratio = radius_update_ratio,
        improvement_break=float(improvement_break),
        verbose=bool(verbose),
    )
    sorted_idx = sorted_idx.squeeze().flatten()
    # final_idx = shuffled[sorted_idx].detach().cpu().numpy().astype(np.int64)
    final_idx = sorted_idx.squeeze().detach().cpu().numpy().astype(np.int64)
    return final_idx


def pca_compression(data, k):
    M, N = data.shape
    if N < k:
        raise Exception(f"Target dimension {k}  should be smaller than original data {N}!")
    
    mean = data.mean(axis=0, keepdims=True)
    Xc = data - mean
    U, S, Vh = np.linalg.svd(Xc, full_matrices=False)
    components = Vh[:k, :]
    Z = Xc @ components.T
    return Z, components, mean

def pca_recover(data, components, mean):
    re_data = data@components + mean
    return re_data

def save_pca_params(save_path, data, components, mean, precision_bits):
    assert precision_bits in [1, 2, 4, 8], "Only support 1,2,4,8 bits quantization."
    
    def normalize_to_bits(arr, bits):
        min_val = np.min(arr)
        max_val = np.max(arr)
        denom = max_val - min_val
        if denom < 1e-10: denom = 1.0
        # Scale to [0, 2^bits - 1]
        scaled = ((arr - min_val) / denom * ((1 << bits) - 1)).round().astype(np.uint8)
        return scaled, float(min_val), float(max_val)

    data_int, d_min, d_max = normalize_to_bits(data, precision_bits)
    comp_int, c_min, c_max = normalize_to_bits(components, precision_bits)
    mean_int, m_min, m_max = normalize_to_bits(mean, precision_bits)

    data_quant = pack_bits(data_int, bits=precision_bits)
    components_quant = pack_bits(comp_int, bits=precision_bits)
    mean_quant = pack_bits(mean_int, bits=precision_bits)
    
    np.savez_compressed(save_path, 
                        data=data_quant, components=components_quant, mean=mean_quant, 
                        bits=precision_bits, 
                        data_shape=data.shape, components_shape=components.shape, mean_shape=mean.shape,
                        d_range=[d_min, d_max], c_range=[c_min, c_max], m_range=[m_min, m_max])

def load_pca_params(load_path):
    npz = np.load(load_path)
    bits = int(npz['bits'])
    
    def restore_from_bits(packed, bits, shape, r_min, r_max):
        # Unpack to integer range
        unpacked_int = unpack_bits(packed, bits=bits, original_shape=shape).astype(np.float32)
        # Scale back to original float range
        return unpacked_int / ((1 << bits) - 1) * (r_max - r_min) + r_min

    data = restore_from_bits(npz['data'], bits, tuple(npz['data_shape']), npz['d_range'][0], npz['d_range'][1])
    components = restore_from_bits(npz['components'], bits, tuple(npz['components_shape']), npz['c_range'][0], npz['c_range'][1])
    mean = restore_from_bits(npz['mean'], bits, tuple(npz['mean_shape']), npz['m_range'][0], npz['m_range'][1])
    
    return data, components, mean

def crop_splats_to_target_size(splats, target_vertex_count):
    n_sidelen = int(target_vertex_count**0.5)
    # needs to be even
    # odd side length makes image_size odd and causes issues when using H264 codec for YUV420
    if n_sidelen % 2 != 0:
        n_sidelen -= 1
    n_crop = splats["means"].shape[0] - n_sidelen**2
    if n_crop <= 0:
        return splats, n_sidelen
    opacities = splats["opacities"]
    keep_indices = np.argsort(-opacities)[:-n_crop]    
    
    # keep_indices = np.argsort(-opacities)[:-n_crop]    

    for k, v in splats.items():
        splats[k] = v[keep_indices]
    return splats, n_sidelen


def get_ply_vertex_count(file_path):
    """
    读取PLY文件中element vertex的数量，不加载整个文件
    
    参数:
        file_path: PLY文件路径
    返回:
        顶点数量（int），若未找到则返回None
    """
    with open(file_path, 'rb') as f:
        header_data = f.read(1024)
    
    # 转换为字符串（处理可能的编码问题）
    try:
        header_str = header_data.decode('utf-8', errors='ignore')
    except UnicodeDecodeError:
        return None
    
    for line in header_str.split('\n'):
        line = line.strip()
        if line.startswith('element vertex'):
            parts = line.split()
            if len(parts) == 3 and parts[2].isdigit():
                return int(parts[2])
    
    return None


def find_mini_vertex_count(ply_list):
    min_vc = float('inf')
    for ply_path in ply_list:
        vc = get_ply_vertex_count(ply_path)
        if vc < min_vc:
            min_vc = vc
    return min_vc


def read_ply(path):
    """读取PLY点云文件"""
    plydata = PlyData.read(path)
    vd = plydata['vertex'].data

    xyz = np.stack([vd['x'], vd['y'], vd['z']], axis=-1).astype(np.float32)
    f_dc = np.stack([vd[f"f_dc_{i}"] for i in range(3)], axis=-1).astype(np.float32)

    rest_cols = sorted([c for c in vd.dtype.names if c.startswith('f_rest_')],
                       key=lambda c: int(c.split('_')[-1]))
    f_rest = np.stack([vd[c] for c in rest_cols], axis=-1).astype(np.float32) if rest_cols else None

    opacities = vd['opacity'].astype(np.float32)
    scales = np.stack([vd[f"scale_{i}"] for i in range(3)], axis=-1).astype(np.float32)
    quats = np.stack([vd[f"rot_{i}"] for i in range(4)], axis=-1).astype(np.float32)

    splats = {
        'means': xyz,
        'opacities': opacities,
        'scales': scales,
        'quats': quats,
        'sh0': f_dc,
    }
    if f_rest is not None:
        splats['shN'] = f_rest

    return splats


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




def log_transform(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def write_image(compress_dir, param_name, img, lossless: bool=True, quality: int=100):
    """
    Compresses the image, currently as lossless webp. Centralized function to change
    image encoding in the future if need be.

    Args:
        compress_dir (str): compression directory
        param_name (str): parameter field name
        img (np.Array): image data as np array

    Returns:
        str: filename
    """
    filename = f"{param_name}.png"
    compress_level = 0 if not lossless else 6
    Image.fromarray(img).save(
        os.path.join(compress_dir, filename),
        format="png",
        compress_level=compress_level  # PNG 压缩级别（核心参数）
    )
    # print(f"✓ {filename}")
    return filename


def preprocess_splats(splats, use_morton=False, pca_dim=12):
    splats['scales'] = np.exp(splats['scales'])
    # 激活 opacities
    splats['opacities'] = np.expand_dims(1/ (1 + np.exp(-splats['opacities'])), axis=-1)

    # 四元数归一化
    quats = splats['quats']
    quats = quats / (np.linalg.norm(quats, axis=1, keepdims=True) + 1e-8)
    neg_mask = quats[:, 3] < 0
    quats[neg_mask] *= -1
    splats['quats'] = quats
    
    AC_cop, pca_components, mean_ac = None, None, None

    if 'shN' in splats:
        # splats["shN"] = splats["shN"].clamp(-6.0, 6.0)
        shN = splats.pop('shN')

        if pca_dim > 0:
            PCA_start_time = time.time()
            AC_cop, pca_components, mean_ac = pca_compression(shN, pca_dim)
            PCA_end_time = time.time()
            PCA_time = PCA_end_time - PCA_start_time
            # print(f"PCA time: {PCA_time:.4f} seconds")

    if use_morton:
        morton_start_time = time.time()
        sorted_idx = morton_sort(splats['means'], max_bits=16)
        morton_end_time = time.time()
        # print(f"Morton sort time: {morton_end_time - morton_start_time:.4f} seconds")
        splats = {k: v[sorted_idx] for k, v in splats.items()}

        # print("2D Morton sort mapping.")
        mortonre_start_time = time.time()
        splats = morton_sorter.sort_splats(splats)
        mortonre_end_time = time.time()
        Morton2_time = mortonre_end_time - mortonre_start_time
        # print(f"Morton2 sort time: {Morton2_time:.4f} seconds")
    return splats, AC_cop, pca_components, mean_ac

def pca_recover(data, components, mean):
    re_data = data@components + mean
    return re_data


def get_pix_fmt(bits):
    if bits <= 8:
        return 'yuv444p'
    elif bits <= 10:
        return 'yuv444p10le'
    elif bits <= 12:
        return 'yuv444p12le'
    else:
        return 'yuv444p16le'

def get_gray_pix_fmt(bits):
    if bits <= 8:
        return 'yuv420p'
    elif bits <= 10:
        return 'yuv420p10le'
    elif bits <= 12:
        return 'yuv420p12le'
    else:
        return 'yuv420p16le'

def write_yuv_metadata(keys, xyz_bits, dc_bits, sh_rest_bits, scales_bits, opacity_bits, quats_bits, pca_dim, image_size, group_size, use_pca, save_pca_params_path, save_path):
    """
    保存元数据到JSON文件
    """
    
    metadata = {}
    for key in keys:
        if key == 'means':
            if xyz_bits > 8:
                metadata['means_high'] = {
                    'bits': 8,
                    'pix_fmt': 'yuv444p',
                }
                metadata['means_low'] = {
                    'bits': xyz_bits - 8,
                    'pix_fmt': get_pix_fmt(xyz_bits - 8),
                }
            else:
                metadata['means'] = {
                    'bits': xyz_bits,
                    'pix_fmt': get_pix_fmt(xyz_bits),
                }
        elif key == 'sh0':
            metadata[f'sh0'] = {
                'bits': dc_bits,
                'pix_fmt': get_pix_fmt(dc_bits),
            }
        elif key == 'scales':
            metadata[key] = {
                'bits': scales_bits,
                'pix_fmt': get_pix_fmt(scales_bits),
            }
        elif key == 'opacities':
            metadata[key] = {
                'bits': opacity_bits,
                'pix_fmt': get_gray_pix_fmt(opacity_bits),
            }
        elif key == 'quats':
            metadata[key] = {
                'bits': quats_bits,
                'pix_fmt': get_pix_fmt(quats_bits),
            }
            metadata['quats_idx'] = {
                'bits': quats_bits,
                'pix_fmt': get_gray_pix_fmt(quats_bits),
            }
        
    
    for key in metadata:
        metadata[key]['width'] = image_size
        metadata[key]['height'] = image_size
        metadata[key]['frames'] = group_size
    
    if use_pca:
        metadata['pca'] = {}
        metadata['pca']['pca_dim'] = pca_dim
        metadata['pca']['params_save_path'] = save_pca_params_path
    
    print("=" * 20)
    print("Meta keys:", list(metadata.keys()))
    print("=" * 20)
    
    with open(save_path, 'w') as f:
        json.dump(metadata, f, indent=4)
        

def morton3D(x, y, z, max_bits = 10):
    N = x.shape[0]
    morton = np.zeros(N, dtype=np.int64)

    for i in range(max_bits):
        bit_mask = 1 << i
        morton |= ((x & bit_mask) << (2 * i)) | ((y & bit_mask) << (2 * i + 1)) | ((z & bit_mask) << (2 * i + 2))

    return morton

def morton2D(x,y, max_bits = 16):
    morton = np.zeros_like(x, dtype=np.int64)
    for i in range(max_bits):
        mask = 1 << i
        morton |= ((x & mask) << i) | ((y & mask) << (i + 1))
    return morton

def morton_sort(points, max_bits=22):
    """
    points: (N, 3) float Tensor
    """
    # Step 1: 归一化 → 映射到整数范围 [0, 2^max_bits)
    coords = points - points.min(axis=0)[0]
    coords = coords / (coords.max(axis=0)[0] + 1e-8)
    quantized = (coords * (2**max_bits - 1)).astype(np.int64)  # (N, 3)

    # Step 2: 计算 Morton 编码
    morton_codes = morton3D(quantized[:, 0], quantized[:, 1], quantized[:, 2], max_bits= max_bits)

    # Step 3: 排序索引
    sorted_idx = np.argsort(morton_codes)
    return sorted_idx


def morton(a):
    x = a & 0x1FFFFF  
    x = (x | x << 32) & 0x1F00000000FFFF
    x = (x | x << 16) & 0x1F0000FF0000FF
    x = (x | x << 8) & 0x100F00F00F00F00F
    x = (x | x << 4) & 0x10C30C30C30C30C3
    x = (x | x << 2) & 0x1249249249249249
    return x



def morton2DEncode(pos: np.ndarray) -> np.ndarray:
    x, y = pos[..., 0], pos[..., 1]
    answer = morton(x) | morton(y) << 1 
    return answer


class morton2DSorter:
    def __init__(self):
        self.cache_key = {}
    
    def morton2d_pixel_order(self, image_size):
        y_coords, x_coords = np.meshgrid(
            np.arange(image_size),
            np.arange(image_size),
            indexing = 'ij'
        )
        x_flat = x_coords.flatten()
        y_flat = y_coords.flatten()
        pos = np.stack([x_flat, y_flat], axis = -1)
        morton_index = morton2DEncode(pos)
        sorted_indices = morton_index.argsort()
        xy_sorted = np.stack([x_flat, y_flat], axis = 1)[sorted_indices]
        x, y = xy_sorted[:,0], xy_sorted[:, 1]
        self.cache_key[image_size] = (x, y)
        return self.cache_key[image_size]

    def sort_splats(self, splats):
        image_size = int(np.sqrt(splats["means"].shape[0]))
        num_points = splats["means"].shape[0]
        if image_size * image_size != num_points:
            raise ValueError(f"Error: vertex count {num_points} is not a perfect square. Crop before compression.")
        x, y = self.morton2d_pixel_order(image_size)
        for k in splats.keys():
            image = np.zeros((image_size, image_size, splats[k].shape[1]), dtype=splats[k].dtype)
            image[y, x, :] = splats[k]
            splats[k] = image.reshape(-1, splats[k].shape[1])
        return splats
    
morton_sorter = morton2DSorter()


def grid_based_alignment(splats1, splats2, grid_size=64):
    """Align two point clouds using spatial grid binning"""
    means1 = splats1['means']
    means2 = splats2['means']
    
    # Find common bounding box
    all_points = np.vstack([means1, means2])
    min_coords = np.min(all_points, axis=0)
    max_coords = np.max(all_points, axis=0)
    
    # Create grid
    grid_spacing = (max_coords - min_coords) / grid_size
    
    def assign_to_grid(points):
        grid_coords = np.floor((points - min_coords) / grid_spacing).astype(int)
        # Clamp to grid bounds
        grid_coords = np.clip(grid_coords, 0, grid_size - 1)
        # Convert to linear indices
        linear_indices = (grid_coords[:, 0] * grid_size * grid_size + 
                         grid_coords[:, 1] * grid_size + 
                         grid_coords[:, 2])
        return linear_indices
    
    grid_indices1 = assign_to_grid(means1)
    grid_indices2 = assign_to_grid(means2)
    
    # Sort by grid indices
    sort_order1 = np.argsort(grid_indices1)
    sort_order2 = np.argsort(grid_indices2)
    
    return sort_order1, sort_order2
