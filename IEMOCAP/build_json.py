import pandas as pd
import json
import os
import re

def build_iemocap_json():
    # 读取下载的 CSV
    csv_path = 'iemocap_text_labels.csv'
    if not os.path.exists(csv_path):
        print(f"错误：找不到 {csv_path}，请先执行第一步下载数据。")
        return

    df = pd.read_csv(csv_path)
    
    # 初始化字典
    train_data = {}
    test_data = {}

    # 关键修改 1: 标签映射字典
    # 将全称映射回 HRG-SSA 需要的简写代码 (sad, fru, neu, ang, exc, hap)
    label_map = {
        'neutral': 'neu',
        'anger': 'ang',
        'happiness': 'hap',
        'happy': 'hap',       # 防御性映射
        'sadness': 'sad',
        'sad': 'sad',         # 防御性映射
        'excitement': 'exc',
        'excited': 'exc',     # 防御性映射
        'frustration': 'fru',
        'frustrated': 'fru'   # 防御性映射
    }

    # 统计计数器
    stats = {'train': 0, 'test': 0, 'skipped': 0}

    print(f"总数据行数: {len(df)}")

    for _, row in df.iterrows():
        # 提取句子ID: Ses01F_impro01_F000
        # 注意：文件名可能带 .wav 后缀，也可能不带，做个防御处理
        filename = row['file']
        u_id = filename.replace('.wav', '')
        
        text = row['transcription']
        
        # 关键修改 2: 使用正确的列名 'major_emotion'
        raw_emotion = row['major_emotion']
        
        # 过滤掉不需要的情感 (如 disgust, fear, surprise, other, xxx)
        if raw_emotion not in label_map:
            stats['skipped'] += 1
            continue
            
        label = label_map[raw_emotion]
        
        # 提取对话ID (DialogID)
        # 规则: Ses01F_impro01_F000 -> 对话ID是 Ses01F_impro01
        # 去掉最后一个下划线后的部分
        dialog_id = '_'.join(u_id.split('_')[:-1])
        
        # 提取角色
        # 规则: 句子ID最后一个字母前的字符. F000 -> F (Female), M011 -> M (Male)
        # 典型的ID格式: Ses01F_impro01_F000 -> 取最后部分的 'F'
        try:
            role_char = u_id.split('_')[-1][0] # 'F' or 'M'
            role = 'f' if role_char == 'F' else 'm'
        except:
            # 如果ID格式异常，默认设为 m，避免报错
            role = 'm'

        # 构建数据对象
        utterance_obj = {
            "text": text,
            "label": label,  # 这里已经是简写了 (neu, ang...)
            "role": role
        }

        # 划分训练集和测试集
        # 标准 IEMOCAP 划分: Session 1-4 -> Train; Session 5 -> Test
        # ID 格式: Ses01... -> 第4个字符是 session 数字
        try:
            session_id = int(u_id[4]) 
        except:
            print(f"警告: 无法解析 Session ID: {u_id}, 跳过")
            continue
        
        target_dict = test_data if session_id == 5 else train_data
        stats_key = 'test' if session_id == 5 else 'train'

        if dialog_id not in target_dict:
            target_dict[dialog_id] = {}
        
        target_dict[dialog_id][u_id] = utterance_obj
        stats[stats_key] += 1

    # 保存文件
    with open('train_data_origin.json', 'w') as f:
        json.dump(train_data, f, indent=4)
    
    with open('test_data_origin.json', 'w') as f:
        json.dump(test_data, f, indent=4)

    print(f"生成完成！")
    print(f"有效训练集句子数: {stats['train']}")
    print(f"有效测试集句子数: {stats['test']}")
    print(f"跳过的数据(非目标情感): {stats['skipped']}")

if __name__ == '__main__':
    build_iemocap_json()