import os
import os.path as osp
import sys
sys.path.append(osp.dirname(osp.dirname(osp.abspath(__file__))))

import time
import json
import numpy as np
import subprocess
from tqdm import tqdm

from utils.codec_utils import read_ply, save_ply, pca_compression, pca_recover, save_pca_params, load_pca_params


def get_psnr(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    if result.returncode == 0:
        stdoutput = result.stdout.splitlines()    
        for line in stdoutput:
            if "Average PSNR" in line:
                psnr_value = float(line.split(":")[-1].strip())
                return psnr_value
    else:
        raise RuntimeError(f"Error during rendering: {result.stderr}")

def ablation_on_pca():
    ply_path = '/mnt/data3/home_dir/liangzhicheng/git/4D/LGSCV/data/DualGS/4K_Actor3_Pipa/ply/00000.ply'
    output_ply = "output/tmp/00000.ply"
    os.makedirs("output/tmp/", exist_ok=True)
    
    splats = read_ply(ply_path)
    
    result = {}
    # no shN
    data = np.concatenate([splats['means'], splats['sh0'], splats['opacities'].reshape(-1, 1), splats['scales'], splats['quats']], axis=-1)
    save_ply(data, output_ply, 0)
    cmd = f'conda run -n fcgs python render.py -i output/tmp/  -t /mnt/data3/home_dir/liangzhicheng/git/4D/LGSCV/data/DualGS/4K_Actor3_Pipa/ply/ --sh_degree 0'
    no_sh_psnr = get_psnr(cmd)
    print("no shN psnr: ", no_sh_psnr)
    result['no_shN_PSNR'] = no_sh_psnr
    
    for pca_dim in tqdm(range(3, 30, 3)):
        result[pca_dim] = {}
        result[pca_dim]['PSNR'] = {}
        
        os.system("rm -rf output/tmp/")
        os.makedirs("output/tmp/", exist_ok=True)
    
        AC_cop, components, mean = pca_compression(splats['shN'], k=pca_dim)
        AC_re = pca_recover(AC_cop, components, mean)
        
        # pca compression shN
        data = np.concatenate([splats['means'], splats['sh0'], AC_re, splats['opacities'].reshape(-1, 1), splats['scales'], splats['quats']], axis=-1)
        save_ply(data, output_ply, 3)
        np.savez("output/tmp/pca_params.npz", data=AC_cop, components=components, mean=mean)
        
        cmd = f'conda run -n fcgs python render.py -i output/tmp/  -t /mnt/data3/home_dir/liangzhicheng/git/4D/LGSCV/data/DualGS/4K_Actor3_Pipa/ply/ --sh_degree 3'
        psnr = get_psnr(cmd)
        result[pca_dim]['PSNR']['PCA_compressed'] = psnr
        
        result[pca_dim]['size'] = {}
        result[pca_dim]['size']['pca_params (Mb)'] = osp.getsize("output/tmp/pca_params.npz") / 1e6
        # pca compression + quant shN
        for precision_bits in [2, 4, 8]:
            os.system("rm -rf output/tmp/")
            os.makedirs("output/tmp/", exist_ok=True)
            
            save_pca_params(f"output/tmp/pca_params_quant_{precision_bits}.npz", AC_cop, components, mean, precision_bits)
            AC_cop_quant_unpack, components_quant_unpack, mean_quant_unpack = load_pca_params(f"output/tmp/pca_params_quant_{precision_bits}.npz")
            
            pca_recover_quant = pca_recover(AC_cop_quant_unpack, components_quant_unpack, mean_quant_unpack)
            
            data = np.concatenate([splats['means'], splats['sh0'], pca_recover_quant, splats['opacities'].reshape(-1, 1), splats['scales'], splats['quats']], axis=-1)
            save_ply(data, output_ply, 3)
            
            cmd = f'conda run -n fcgs python render.py -i output/tmp/  -t /mnt/data3/home_dir/liangzhicheng/git/4D/LGSCV/data/DualGS/4K_Actor3_Pipa/ply/ --sh_degree 3'
            psnr = get_psnr(cmd)
            result[pca_dim]['PSNR'][f'PCA_compressed_quant_{precision_bits}'] = psnr
            
            result[pca_dim]['size'][f'pca_params_quant_{precision_bits} (Mb)'] = osp.getsize(f"output/tmp/pca_params_quant_{precision_bits}.npz") / 1e6
    return result

if __name__ == "__main__":
    output_dir = 'output/ablation_study/'
    os.makedirs(output_dir, exist_ok=True)
    result = ablation_on_pca()
    with open(f"{output_dir}/pca_ablation_result.json", 'w') as f:
        json.dump(result, f, indent=4)