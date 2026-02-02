import os
import os.path as osp
import time
import logging
import json


from encoder import main as encoder_main, encoder_params
from zip3dv.decompress_video_2_ckpt import SOGSVBPDecompressorMerged


qp_means = [0, 0, 0, 0, 0]
qp_dc = [0, 7, 7, 7, 7]
qp_scales = [0, 7, 7, 12, 12]
qp_opacity = [0, 7, 17, 17, 22]
qp_quats = [0, 2, 2, 7, 17]



if __name__ == "__main__":
    dataset = 'DualGS/4K_Actor3_Pipa'
    for ind in range(len(qp_means)):
        output_dir = osp.join("output", "exp", f"qp_{qp_means[ind]}_{qp_dc[ind]}_{qp_scales[ind]}_{qp_opacity[ind]}_{qp_quats[ind]}")
        cmd = f"python codec.py -d {dataset} -o {output_dir} --qp_scales {qp_scales[ind]} --qp_opacity {qp_opacity[ind]} --qp_dc {qp_dc[ind]}  --qp_quats {qp_quats[ind]}  --sh_degree 3"
        print(f"Running command: {cmd}")
        os.system(cmd)
        
        # delete decompressed ply files to save space
        decompressed_ply_dir = osp.join(output_dir, dataset, "decompressed_ply")
        if not osp.exists(decompressed_ply_dir):
            continue
        for file_name in os.listdir(decompressed_ply_dir):
            if file_name == "00000.ply":
                continue
            if not os.path.isfile(osp.join(decompressed_ply_dir, file_name)):
                continue
            file_path = osp.join(decompressed_ply_dir, file_name)
            os.remove(file_path)
        