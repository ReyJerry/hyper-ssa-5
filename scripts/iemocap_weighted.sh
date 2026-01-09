#!/bin/bash
# IEMOCAP数据集，加权损失，num_implicit_edges=8,16,32,64
source /home/jiaxihu/miniconda3/bin/activate hyper
cd "$(dirname "$0")/.."
echo "当前工作目录已切换至: $(pwd)"
BASE_DIR="experiment/experiments_gpu2_iemocap_weighted"
echo "创建总实验目录: $BASE_DIR"
mkdir -p $BASE_DIR

echo "开始运行 IEMOCAP 加权损失实验..."
echo "======================================"
for lr in 3e-5 2e-5 1e-5; do
    for gat in 1 2 3; do
        for edges in 8 16 32 64; do
            echo "----------------------------------------------------"
            echo "正在运行配置: LR=$lr | Implicit Edges=$edges | gat=$gat"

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
                -batch_size 8 \
                -gat $gat \
                -use_gat \
                -learning_rate $lr
            
            if [ $? -eq 0 ]; then
                echo "✓ LR=$lr | Implicit Edges=$edges | gat=$gat 完成"
            else
                echo "✗ LR=$lr | Implicit Edges=$edges | gat=$gat 失败"
                exit 1
            fi
            
            echo "等待 10 秒后开始下一个实验..."
            sleep 10
        done
    done
done

echo "======================================"
echo "所有 IEMOCAP 加权损失实验完成！"
echo "结果保存在: $BASE_DIR"