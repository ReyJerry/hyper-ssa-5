import pickle
import os
import sys

# 设置路径
DATA_DIR = './IEMOCAP'
PKL_PATH = os.path.join(DATA_DIR, 'encoded_data.pkl')

def patch_pickle():
    if not os.path.exists(PKL_PATH):
        print(f"错误: 找不到文件 {PKL_PATH}")
        print("请确保你有一个旧版本的 encoded_data.pkl 在该目录下。")
        return

    print(f"正在加载 {PKL_PATH} ...")
    with open(PKL_PATH, 'rb') as f:
        data = pickle.load(f)

    print("开始为数据打补丁 (添加 label_history)...")
    
    # 遍历 train, dev, test
    for split in ['train', 'dev', 'test']:
        if split not in data:
            continue
            
        print(f"处理 {split} 集...")
        split_data = data[split]
        
        # split_data 是一个字典，key是对话长度(turn_num)，value是对话列表
        for turn_key, dialogues in split_data.items():
            for dialogue in dialogues:
                # dialogue 是一个列表，包含该对话的所有话语(utterance)字典
                
                # 1. 先获取整个对话的所有情感标签，作为参考
                full_dialogue_labels = [utt['emotion_label'] for utt in dialogue]
                
                # 2. 遍历每句话，补全 label_history
                for i, utt in enumerate(dialogue):
                    # 我们需要确保 label_history 的长度与 text_history/audio_history 一致
                    # Reader 的逻辑是：history 包含 [前文...前文, 当前句]
                    
                    # 获取当前已有的 history 长度 (以此为准)
                    if 'history' in utt:
                        target_len = len(utt['history'])
                    elif 'text_history' in utt: # 有些版本叫 text_history
                        target_len = len(utt['text_history'])
                    else:
                        print("警告: 找不到 history 字段，跳过")
                        target_len = 1
                    
                    # 截取对应的标签历史
                    # 结束索引是 i+1 (包含当前句)
                    # 开始索引由长度决定
                    start_index = (i + 1) - target_len
                    if start_index < 0: start_index = 0
                    
                    label_hist = full_dialogue_labels[start_index : i+1]
                    
                    # 写入新字段
                    utt['label_history'] = label_hist
                    
                    # 双重检查长度
                    assert len(utt['label_history']) == target_len, \
                        f"长度不匹配! Hist: {target_len}, Label: {len(utt['label_history'])}"

    # 保存回原文件
    print(f"正在保存修复后的文件到 {PKL_PATH} ...")
    with open(PKL_PATH, 'wb') as f:
        pickle.dump(data, f)
    
    print("完成！现在可以运行 main.py 了。")

if __name__ == "__main__":
    patch_pickle()