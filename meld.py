import pickle
import collections

# 定义标签映射（来源于 labels_map.py）
MELD_EMOTIONS = {
    0: 'anger', 
    1: 'surprise', 
    2: 'disgust', 
    3: 'fear', 
    4: 'neutral', 
    5: 'sadness', 
    6: 'joy'
}
IEMOCAP_EMOTIONS = {0: 'happiness', 1: 'sadness', 2: 'neutral', 3: 'anger', 4: 'excitement', 5: 'frustration'}

def count_labels_in_pkl(pkl_path, dataset_name='meld'):
    # 选择对应的映射表
    id_to_label = MELD_EMOTIONS if dataset_name.lower() == 'meld' else IEMOCAP_EMOTIONS
    
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print(f"错误：找不到文件 {pkl_path}")
        return

    # 遍历 train, dev, test
    for split in ['train', 'dev', 'test']:
        if split not in data:
            continue
            
        counter = collections.Counter()
        split_data = data[split]
        
        # 数据结构: {turn_num: [dialogue1, dialogue2, ...]}
        # 每个 dialogue 是 [utt1, utt2, ...]
        for turn_num in split_data:
            for dialogue in split_data[turn_num]:
                for utt in dialogue:
                    label_id = utt.get('emotion_label')
                    if label_id is not None:
                        label_name = id_to_label.get(label_id, f"Unknown_ID_{label_id}")
                        counter[label_name] += 1
        
        print(f"\n--- {dataset_name} {split.upper()} 集标签分布 ---")
        total = sum(counter.values())
        # 按数量降序排列输出
        for label, count in counter.most_common():
            percentage = (count / total) * 100 if total > 0 else 0
            print(f"{label:12}: {count:5} ({percentage:5.2f}%)")
        print(f"总计话语数: {total}")

if __name__ == "__main__":
    # 请根据实际情况修改路径和数据集名称 ('meld' 或 'iemocap')
    count_labels_in_pkl('./MELD/encoded_data.pkl', dataset_name='meld')
    count_labels_in_pkl('./IEMOCAP/encoded_data.pkl', dataset_name='iemocap')
    # count_labels_in_pkl('./IEMOCAP/encoded_data.pkl', dataset_name='iemocap')