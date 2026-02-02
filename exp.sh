python compress_ckpt_2_image_with_sogs.py -s data/lhm/boxing1 -o output/lhm/boxing1/feature_image --pca_dim 9 && python compress_sogs_image_2_video_vbp_merged_2d.py -i output/lhm/boxing1/feature_image -o output/lhm/boxing1/feature_video

rm -fr output/lhm/boxing1/ && python compress_ckpt_2_image_with_sogs.py --sh_bits 4 --pca_dim 12 && python compress_image_2_video.py --qp 0 && python decompress_video_2_ckpt.py && bash render.sh

ca fcgs
python render.py

rm -fr output/mv-motion/p2_guitar/ && python encoder.py --qp 0 --pca_dim 12 && python decomp
ress_video_2_ckpt.py && bash render.sh