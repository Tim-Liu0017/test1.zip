import os
import os.path as osp
import argparse
import logging
import time
from zip3dv.compress_ckpt_2_image_with_sogs import Ckpt2ImageCodec
from zip3dv.compress_image_2_video import encode_images_to_video

def encoder_params():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", type=str,
                        default="DualGS/4K_Actor3_Pipa")
    parser.add_argument("-o", "--output", type=str,
                        default="output")
    parser.add_argument("--frame_start", type=int, default=0)
    parser.add_argument("--frame_end", type=int, default=19)
    parser.add_argument("--group_size", type=int, default=20)
    parser.add_argument("--xyz_bits", type=int, default=16, help="坐标位深度（16）")
    parser.add_argument("--dc_bits", type=int, default=8, help="dc位深度（8）")
    parser.add_argument("--sh_rest_bits", type=int, default=4, help="SH位深度（4）")
    parser.add_argument("--scales_bits", type=int, default=8, help="scales位深度（8）")
    parser.add_argument("--opacity_bits", type=int, default=8, help="opacity位深度（8）")
    parser.add_argument("--quats_bits", type=int, default=8, help="四元数位深度（8）")
    parser.add_argument("--sh_degree", type=int, default=3, help="球谐函数阶数（0表示不编码SH）")
    parser.add_argument("--pca_dim", type=int, default=12, help="PCA降维维度（0表示不降维）")
    parser.add_argument("--no_plas_sort", action='store_true', help="禁用PLAS排序")
    parser.add_argument("--no_grid_alignment", action='store_true', help="禁用PLAS排序前的网格对齐")
    parser.add_argument("--use_morton", action='store_true', help="预处理中使用Morton排序")
    parser.add_argument("--improvement_break", type=float, default=1e-4, help="PLAS停止阈值（越小越精细但更慢）")
    parser.add_argument("--qp_scales", type=int, default=20, help="编码质量参数（越小质量越高）")
    parser.add_argument("--qp_opacity", type=int, default=22, help="编码质量参数（越小质量越高）")
    parser.add_argument("--qp_dc", type=int, default=22, help="编码质量参数（越小质量越高）")
    parser.add_argument("--qp_sh_rest", type=int, default=22, help="编码质量参数（越小质量越高）")
    parser.add_argument("--qp_means", type=int, default=0, help="编码质量参数（越小质量越高）")
    parser.add_argument("--qp_quats", type=int, default=22, help="编码质量参数（越小质量越高）")
    parser.add_argument("--codec", type=str, default="libx264", help="视频编码器")
    parser.add_argument("--max_workers", type=int, help="最大并行工作线程数")
    parser.add_argument("--sort_seed", type=int, default=0, help="PLAS随机打乱的种子（保证可复现）")
    parser.add_argument("--plas_verbose", action="store_true", help="打印PLAS详细日志（很慢）")
    parser.add_argument("--log_level", type=str, default="INFO")

    args = parser.parse_args()
    return args

def main(args):

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    os.makedirs(args.output, exist_ok=True)

    # print args
    logging.info("=" * 30 + time.strftime("Test time: %Y-%m-%d %H:%M:%S") + "=" * 30)
    logging.info("=" * 30 + " Encoder Configuration " + "=" * 30)
    for arg, val in vars(args).items():
        logging.info(f"{arg}: {val}")
        
    if not args.max_workers:
        args.max_workers = min(os.cpu_count(), args.group_size)
    print(f"设置最大并行工作线程数为 {args.max_workers}")
    
    data_root = 'data/'
    source_dir = osp.join(data_root, args.dataset)
    output_dir = osp.join(args.output, args.dataset)
    # Phase 1: convert PLY to compressed feature images
    phase_1_output = osp.join(output_dir, "feature_image") 
    os.makedirs(phase_1_output, exist_ok=True)

    compressor = Ckpt2ImageCodec(
        phase_1_output,
        xyz_bits=args.xyz_bits,
        dc_bits=args.dc_bits,
        sh_rest_bits= args.sh_rest_bits,
        scales_bits=args.scales_bits,
        opacity_bits=args.opacity_bits,
        quats_bits=args.quats_bits,
        group_size=args.group_size,
        pca_dim=args.pca_dim,
        use_morton=args.use_morton,
        improvement_break=args.improvement_break,
        max_workers=args.max_workers,
        sort_seed=args.sort_seed,
        plas_verbose=args.plas_verbose,
    )

    # 收集PLY文件
    ply_files = []
    for frame in range(args.frame_start, args.frame_end + 1):
        ply_path = os.path.join(source_dir, "ply", f"{frame:05d}.ply")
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
            group_files, group_idx, frame_start, use_plas_sort=not args.no_plas_sort, use_morton=args.use_morton, use_grid_alignment=not args.no_grid_alignment
        )

    compressor.save_metadata()
    
    # Phase 2: encode images to videos
    phase_2_output = osp.join(output_dir, "feature_video")
    os.makedirs(phase_2_output, exist_ok=True)
    total_video_size = encode_images_to_video(
        base_dir=phase_1_output,
        out_dir=phase_2_output,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        group_size=args.group_size,
        qp_scales=args.qp_scales, qp_opacity=args.qp_opacity, qp_dc=args.qp_dc, qp_sh_rest=args.qp_sh_rest, qp_means=args.qp_means, qp_quats=args.qp_quats,
        codec=args.codec,
        max_workers=args.max_workers
    )
    
    # calculate total size
    # calculate PCA size
    pca_size = 0
    for root, dirs, files in os.walk(phase_1_output):
        for file in files:
            if file.startswith("shN_pca") and file.endswith('.npz'):
                pca_size += os.path.getsize(os.path.join(root, file))
    
    total_size = total_video_size + pca_size
    logging.info("-" * 30 + " Compression Results " + "-" * 30)
    logging.info(f"Total video size: {total_video_size / (1024*1024):.2f} MB")
    logging.info(f"Total PCA size: {pca_size / (1024*1024):.2f} MB")
    logging.info(f"Overall total compressed size: {total_size / (1024*1024):.2f} MB")
    
    # calcuate total input size
    input_size = 0
    for i in range(args.frame_start, args.frame_end + 1):
        ply_path = ply_files[i]
        if os.path.exists(ply_path):
            input_size += os.path.getsize(ply_path)
    
    logging.info(f"Total input PLY size: {input_size / (1024*1024):.2f} MB")
    logging.info(f"Compression ratio: {input_size / total_size:.2f}x. proportion: {total_size / input_size:.2f}")
    return phase_2_output, input_size, total_size, pca_size, total_video_size
    
if __name__ == "__main__":
    args = encoder_params()
    main(args)