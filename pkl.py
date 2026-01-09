import pickle
import pandas as pd
import numpy as np
import os

def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def save_pkl(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def convert_meld_features_v2():
    # === 配置路径 ===
    raw_pkl_path = './MELD/MELD_features_raw1.pkl'
    
    # 输出特征路径
    audio_out_path = './MELD/audio_features_opensmile.pkl' 
    video_out_path = './MELD/video_features.pkl'
    
    # 原始 CSV 路径
    csv_files = {
        'train': './MELD/train_sent_emo.csv',
        'dev':   './MELD/dev_sent_emo.csv',
        'test':  './MELD/test_sent_emo.csv'
    }
    
    # 输出清洗后的 CSV 路径 (防止代码读取不存在的特征而报错)
    clean_csv_files = {
        'train': './MELD/train_sent_emo_clean.csv',
        'dev':   './MELD/dev_sent_emo_clean.csv',
        'test':  './MELD/test_sent_emo_clean.csv'
    }

    print(f"正在加载原始全量文件: {raw_pkl_path} ...")
    raw_data = load_pkl(raw_pkl_path)
    
    # === 解析数据结构 ===
    # Index 0: Utterance IDs (映射表) -> {DiaID: [ID1, ID2, ...]}
    # Index 4: Audio (300 dim)
    # Index 5: Video (342 dim)
    
    id_mapping_dict = raw_data[0]
    raw_audio_dict = raw_data[4]
    raw_video_dict = raw_data[5]

    # 准备输出容器
    audio_features_out = {'train': {}, 'dev': {}, 'test': {}}
    video_features_out = {'train': {}, 'dev': {}, 'test': {}}
    
    total_found = 0
    total_missing = 0

    # === 开始处理 ===
    for split, csv_path in csv_files.items():
        if not os.path.exists(csv_path):
            print(f"错误: 找不到文件 {csv_path}")
            continue
            
        print(f"\n正在处理 {split} 集...")
        df = pd.read_csv(csv_path)
        valid_rows = [] # 用于存储存在特征的行
        
        for _, row in df.iterrows():
            dia_id = row['Dialogue_ID']
            utt_id = row['Utterance_ID']
            feature_key = f"dia{dia_id}_utt{utt_id}"
            
            # 1. 检查对话是否存在于映射表中
            if dia_id not in id_mapping_dict:
                # 这种通常是整个对话都被移除了 (如 Dialogue 60)
                total_missing += 1
                continue
                
            # 2. 获取该对话的所有有效 Utterance ID 列表
            # 例如: [0, 1, 5, 6]
            utt_id_list = id_mapping_dict[dia_id]
            
            # 3. 检查当前 Utterance ID 是否在列表里
            if utt_id in utt_id_list:
                # 找到它在列表中的真实索引位置 (index)
                real_index = utt_id_list.index(utt_id)
                
                # 使用真实索引提取特征
                try:
                    audio_feat = raw_audio_dict[dia_id][real_index]
                    video_feat = raw_video_dict[dia_id][real_index]
                    
                    # 存入结果
                    audio_features_out[split][feature_key] = audio_feat
                    video_features_out[split][feature_key] = video_feat
                    
                    # 将该行添加到有效行列表
                    valid_rows.append(row)
                    total_found += 1
                except IndexError:
                    print(f"索引越界异常: Dia {dia_id} Utt {utt_id} Index {real_index}")
            else:
                # 虽然对话在，但这具体的某一句话被过滤了
                # print(f"缺失: Dia {dia_id} Utt {utt_id} 不在特征包中")
                total_missing += 1

        # 保存清洗后的 CSV
        clean_df = pd.DataFrame(valid_rows)
        # 保持原始列顺序 (如果需要)
        clean_df = clean_df[df.columns]
        save_csv_path = clean_csv_files[split]
        clean_df.to_csv(save_csv_path, index=False)
        print(f"  -> 已保存清洗后的标签文件: {save_csv_path}")
        print(f"  -> 原始行数: {len(df)}, 清洗后: {len(clean_df)}, 丢弃: {len(df)-len(clean_df)}")

    # === 保存特征文件 ===
    print(f"\n总计成功提取: {total_found} 条")
    print(f"总计丢弃缺失: {total_missing} 条")
    
    print(f"正在保存音频特征到: {audio_out_path}")
    save_pkl(audio_features_out, audio_out_path)
    
    print(f"正在保存视觉特征到: {video_out_path}")
    save_pkl(video_features_out, video_out_path)
    
    print("\n【后续操作指南】")
    print("1. 特征文件已生成完毕 (Audio=300维, Video=342维)。")
    print("2. 关键：为了避免 'KeyError'，请修改 preprocess.py，让它读取生成的 '_clean.csv' 文件！")
    print("   或者将生成的 'train_sent_emo_clean.csv' 重命名覆盖原始的 CSV 文件。")

if __name__ == "__main__":
    convert_meld_features_v2()