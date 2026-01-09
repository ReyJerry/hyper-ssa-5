#!/bin/bash
# MELD数据集，加权损失，num_implicit_edges=8,16,32,64
source /home/jiaxihu/miniconda3/bin/activate hyper
cd "$(dirname "$0")/.."
echo "当前工作目录已切换至: $(pwd)"
BASE_DIR="experiment/experiments_gpu3_meld_focal"
echo "创建总实验目录: $BASE_DIR"
mkdir -p $BASE_DIR

echo "开始运行 NEW MELD 加权损失实验..."
echo "======================================"
for fw in 1.0 5.0 10.0; do
    for gat in 2 3; do
        for edges in 8 16 32 64; do
            echo "----------------------------------------------------"
            echo "正在运行配置: focal_weight=$fw | Implicit Edges=$edges | GAT=$gat"

            CUDA_VISIBLE_DEVICES=3 python main.py \
                -base_output_dir $BASE_DIR \
                -backbone ./pretrained_model \
                -run_type train \
                -dataset MELD-dev=test \
                -num_implicit_edges $edges \
                -use_focal_loss \
                -emotion_first \
                -use_video_mode \
                -use_audio_mode \
                -batch_size 8 \
                -gat $gat\
                -use_gat \
                -epochs 20 \
                -focal_weight $fw \
            
            if [ $? -eq 0 ]; then
                echo "✓ focal_weight=$fw | Implicit Edges=$edges | gat=$gat 完成"
            else
                echo "✗ focal_weight=$fw | Implicit Edges=$edges | gat=$gat 失败"
                exit 1
            fi
        done
    done
done

echo "======================================"
echo "所有 NEW MELD 加权损失实验完成！"
echo "结果保存在: $BASE_DIR"