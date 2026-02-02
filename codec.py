import os
import os.path as osp
import json
import time
import logging
import subprocess
from encoder import main as encoder_main, encoder_params
from zip3dv.decompress_video_2_ckpt import SOGSVBPDecompressorMerged

if __name__ == "__main__":
    args = encoder_params()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    os.makedirs(args.output, exist_ok=True)
    log_path = osp.join(args.output, "exp.log")
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logging.getLogger().addHandler(file_handler)

    exp_result = {}
    exp_result['encoding_params'] = vars(args)
    
    start_time = time.time()
    encoding_output_path, input_size, total_size, pca_size, total_video_size = encoder_main(args)
    end_time = time.time()
    encoding_time = end_time - start_time
    logging.info(f"★ Encoding finished: {encoding_time:.2f} seconds ★")
    exp_result['compression'] = {}
    exp_result['compression']['input_size (Mb)'] = input_size / 1024**2
    exp_result['compression']['pca_size (Mb)'] = pca_size / 1024**2
    exp_result['compression']['total_video_size (Mb)'] = total_video_size / 1024**2
    exp_result['compression']['total_compressed_size (Mb)'] = total_size / 1024**2
    exp_result['compression']['compression_ratio'] = total_size / 1024**2 
    exp_result['encoding_time'] = encoding_time
    
    
    decoding_output_path = osp.join(args.output, args.dataset, 'decompressed_ply')
    decompressor = SOGSVBPDecompressorMerged(
        encoding_output_path,
        decoding_output_path,
        sh_degree=args.sh_degree
    )
    start_time = time.time()
    decompressor.decompress_all()
    end_time = time.time()
    decompression_time = end_time - start_time
    logging.info(f"★ Decompression finished: {decompression_time:.2f} seconds ★")
    exp_result['decompression_time'] = decompression_time
    
    # render first frame for quick check
    cmd = f'conda run -n fcgs python render.py -i {osp.join(args.output, args.dataset, "decompressed_ply")} -t {osp.join("data", args.dataset, "ply")} --sh_degree {args.sh_degree}'
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    if result.returncode != 0:
        logging.error(f"Error during rendering: {result.stderr}")
    else:
        exp_result['quality_metrics'] = {}
        stdoutput = result.stdout.splitlines()
        for line in stdoutput:
            if "Average PSNR" in line:
                psnr_value = float(line.split(":")[-1].strip())
                exp_result['quality_metrics']['psnr'] = psnr_value
                logging.info(f"Average PSNR: {psnr_value}")
                break
            if 'Average SSIM' in line:
                ssim_value = float(line.split(":")[-1].strip())
                exp_result['quality_metrics']['ssim'] = ssim_value
                logging.info(f"Average SSIM: {ssim_value}")
            if 'Average LPIPS' in line:
                lpips_value = float(line.split(":")[-1].strip())
                exp_result['quality_metrics']['lpips'] = lpips_value
                logging.info(f"Average LPIPS: {lpips_value}")
    
    # save exp_result to json
    exp_json_path = osp.join(args.output, args.dataset, "exp_result.json")
    with open(exp_json_path, 'w') as f:
        json.dump(exp_result, f, indent=4)
    