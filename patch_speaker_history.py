import pickle
import os
import sys

# === 配置路径 ===
# 注意：你正在运行 IEMOCAP 实验，所以这里要改成 IEMOCAP
DATA_DIR = './MELD' 
PKL_PATH = os.path.join(DATA_DIR, 'encoded_data.pkl')

def patch_pickle():
    # 1. 检查文件是否存在
    if not os.path.exists(PKL_PATH):
        print(f"❌ 错误: 找不到文件 {PKL_PATH}")
        print("!!! 关键提示 !!!")
        print("你之前删除了这个文件，但因为缺少 raw audio features 无法重新生成。")
        print("请务必先从回收站还原旧的 encoded_data.pkl，然后再运行此脚本。")
        return

    print(f"正在加载 {PKL_PATH} ...")
    try:
        with open(PKL_PATH, 'rb') as f:
            data = pickle.load(f)
    except Exception as e:
        print(f"加载失败: {e}")
        return

    print("开始为数据打补丁 (添加 speaker_history)...")
    
    count = 0
    # 遍历 train, dev, test
    for split in ['train', 'dev', 'test']:
        if split not in data:
            continue
            
        print(f"正在处理 {split} 集...")
        split_data = data[split]
        
        # split_data 结构: dict[turn_len] -> list[dialogues] -> list[utterances]
        for turn_key, dialogues in split_data.items():
            for dialogue in dialogues:
                # 1. 获取整个对话的所有说话人列表 (Ground Truth)
                # 假设每句话里都有 'speaker' 字段 (MELD/IEMOCAP 标准格式)
                if 'speaker' not in dialogue[0]:
                    print("警告: 话语中找不到 'speaker' 字段，无法修复！")
                    continue
                    
                full_dialogue_speakers = [utt['speaker'] for utt in dialogue]
                
                # 2. 遍历每句话，补全 speaker_history
                for i, utt in enumerate(dialogue):
                    # 获取当前已有的 history 长度作为参考
                    if 'history' in utt:
                        target_len = len(utt['history'])
                    elif 'text_history' in utt: 
                        target_len = len(utt['text_history'])
                    else:
                        # 如果都没有，说明可能是第一句或者窗口为0，默认长度1
                        target_len = 1
                    
                    # 计算切片范围 (滑动窗口逻辑)
                    # 结束索引是 i+1 (包含当前句)
                    # 开始索引 = 结束索引 - 窗口长度
                    start_index = (i + 1) - target_len
                    if start_index < 0: start_index = 0
                    
                    # 截取对应的说话人历史
                    spk_hist = full_dialogue_speakers[start_index : i+1]
                    
                    # 写入新字段
                    utt['speaker_history'] = spk_hist
                    count += 1
                    
                    # 简单验证
                    if len(utt['speaker_history']) != target_len:
                         print(f"Warning: 长度不匹配 at {split} index {i}. Target: {target_len}, Got: {len(utt['speaker_history'])}")

    print(f"已处理 {count} 条话语。")
    
    # 保存回原文件
    print(f"正在保存修复后的文件到 {PKL_PATH} ...")
    with open(PKL_PATH, 'wb') as f:
        pickle.dump(data, f)
    
    print("✅ 完成！speaker_history 已注入。现在可以运行 main.py 了。")

if __name__ == "__main__":
    patch_pickle()