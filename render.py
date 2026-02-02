import argparse
import os
import os.path as osp
import logging
from evaluate.benchmark_utils import calculate_average_psnr, calculate_average_ssim, calculate_average_lpips, calculate_average_dssim, render_multiview_images, get_ply_vertex_count, get_folder_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_dir", type=str, default="output/mv-motion/p2_guitar/decompressed_ply")
    parser.add_argument("-t", "--gt_dir", type=str, default="data/mv-motion/p2_guitar/ply")
    parser.add_argument("--sh_degree", type=int, default=3, help="球谐函数阶数")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, "INFO"),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    
    decompressed_dir = args.input_dir
    original_dir = args.gt_dir
    # render first original file
    goal_file = os.path.join(original_dir, "00000.ply")
    ori_render_output_dir = os.path.join(args.input_dir, "rendered_images_ori")
    if not os.path.exists(osp.join(ori_render_output_dir, "view_000.png")):
        os.makedirs(ori_render_output_dir, exist_ok=True)
        if 'lhm' in args.input_dir:
            sh_degree = 0
        else:
            sh_degree = 3
        render_multiview_images(goal_file, ori_render_output_dir, sh_degree=sh_degree)
        
    # render first file
    decompressed_ply = osp.join(decompressed_dir, "00000.ply")
    render_output_dir = osp.join(args.input_dir, "rendered_images")
    os.makedirs(render_output_dir, exist_ok=True)
    render_multiview_images(decompressed_ply, render_output_dir, args.sh_degree)
    print(f"Rendered images saved to {render_output_dir}")
    
    psnr = calculate_average_psnr(ori_render_output_dir, render_output_dir)
    # ssim = calculate_average_ssim(ori_render_output_dir, render_output_dir)
    # lpips = calculate_average_lpips(ori_render_output_dir, render_output_dir)
    print(f"Average PSNR: {psnr}")
    # print(f"Average SSIM: {ssim}")
    # print(f"Average LPIPS: {lpips}")
    