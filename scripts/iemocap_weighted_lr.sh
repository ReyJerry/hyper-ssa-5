#!/bin/bash
# IEMOCAP数据集，加权损失，num_implicit_edges=8,16,32,64
source /home/jiaxihu/miniconda3/bin/activate hyper
cd "$(dirname "$0")/.."
echo "当前工作目录已切换至: $(pwd)"
BASE_DIR="experiment/experiments_gpu2_iemocap_weighted_lr"
echo "创建总实验目录: $BASE_DIR"
mkdir -p $BASE_DIR

echo "开始运行 IEMOCAP 加权损失实验..."
echo "======================================"
for lr in 1.2e-4 1e-4; do
    for slr in 2e-4 1.5e-4; do
        for edges in 8 16; do
            echo "----------------------------------------------------"
            echo "正在运行配置: LR=$lr | SLR=$slr | Implicit Edges=$edges"

            CUDA_VISIBLE_DEVICES=0 python main.py \
                -base_output_dir $BASE_DIR \
                -backbone ./pretrained_model \
                -run_type train \
                -dataset iemocap \
                -num_implicit_edges $edges \
                -use_weighted_loss \
                -emotion_first \
                -use_video_mode \
                -use_audio_mode \
                -batch_size 32 \
                -gat 3\
                -use_gat \
                -epochs 50 \
                -learning_rate $lr \
                -s_learning_rate $slr
            
            if [ $? -eq 0 ]; then
                echo "✓ LR=$lr | SLR=$slr | Implicit Edges=$edges 完成"
            else
                echo "✗ LR=$lr | SLR=$slr | Implicit Edges=$edges 失败"
                exit 1
            fi
        done
    done
done

echo "======================================"
echo "所有 IEMOCAP 加权损失实验完成！"
echo "结果保存在: $BASE_DIR"