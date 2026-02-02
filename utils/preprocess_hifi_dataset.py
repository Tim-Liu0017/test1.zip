"""
create symlink to the reconstruction ply file for each sequence
"""
import os
import os.path as osp
from pathlib import Path
from tqdm import tqdm


def find_max_iter(input_dir):
    max_iter = -1
    for file in os.listdir(input_dir):
        if file.startswith('iteration_'):
            iter_num = int(file.split('_')[-1])
            if iter_num > max_iter:
                max_iter = iter_num
    return max_iter

reconstruction_output_dir = '/mnt/data3/home_dir/liangzhicheng/git/4D/VideoGS/output/'
output_dir = 'data'
MAX_SEQ_ID = 100

for dataset in ['Hifi4G', 'DualGS']:
    for instance in os.listdir(osp.join(reconstruction_output_dir, dataset)):
        print(f'Processing {dataset} - {instance}')
        instance_output_seq_dir = osp.join(output_dir, dataset, instance, 'ply')
        os.makedirs(instance_output_seq_dir, exist_ok=True)
        instance_dir = osp.join(reconstruction_output_dir, dataset, instance)
        for seq_id in tqdm(os.listdir(osp.join(instance_dir, 'checkpoint'))):
            ply_dir = osp.join(instance_dir, 'checkpoint', seq_id, 'point_cloud')
            if not os.path.exists(ply_dir):
                print(f'Warning: ply_dir {ply_dir} does not exist, skipping.')
                continue
            if int(seq_id) > MAX_SEQ_ID:
                continue
            max_iter = find_max_iter(ply_dir)
            ply_path = Path(osp.join(ply_dir, f'iteration_{max_iter}', 'point_cloud.ply'))
            target_ply_path = Path(osp.join(instance_output_seq_dir, f'{int(seq_id):05d}.ply'))
            if target_ply_path.exists():
                target_ply_path.unlink()
            target_ply_path.symlink_to(ply_path)
        
            