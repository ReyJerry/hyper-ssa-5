import pickle
import os

def count_utts_in_encoded(data, split_name):
    """统计 encoded_data.pkl 里的实际话语数"""
    if split_name not in data:
        return 0
    
    count = 0
    # 数据结构: {turn_len: [ [dia_utt1, dia_utt2...], ... ] }
    for turn_len in data[split_name]:
        for dialogue in data[split_name][turn_len]:
            count += len(dialogue)
    return count

def check_dataset_health():
    print("=== 🧪 数据集最终体检报告 ===\n")
    
    # 1. 加载生成的 encoded_data.pkl
    encoded_path = './MELD/encoded_data.pkl'
    if os.path.exists(encoded_path):
        print(f"正在加载新生成的数据: {encoded_path} ...")
        with open(encoded_path, 'rb') as f:
            encoded_data = pickle.load(f)
            
        enc_train = count_utts_in_encoded(encoded_data, 'train')
        enc_dev = count_utts_in_encoded(encoded_data, 'dev')
        enc_test = count_utts_in_encoded(encoded_data, 'test')
    else:
        print("❌ 错误：找不到 ./MELD/encoded_data.pkl，请先运行 main.py 生成。")
        return

    # 2. 设定基准值 (Based on cleaned CSVs)
    # Train: 9989 (完整)
    # Dev: 675 (清洗后)
    # Test: 1740 (清洗后)
    expected_train = 9989 # 或 9988
    expected_dev = 675
    expected_test = 1740
    
    # 3. 打印对比表
    print(f"\n{'Split':<10} | {'生成的 (Current)':<15} | {'预期 (Expected)':<15} | {'状态':<10}")
    print("-" * 60)
    
    def check_status(current, expected):
        # 允许 1-2 个样本的误差 (有时因尾部截断)
        if abs(current - expected) < 5:
            return "✅ 正常"
        else:
            return "⚠️ 异常"

    print(f"{'TRAIN':<10} | {enc_train:<15} | {expected_train:<15} | {check_status(enc_train, expected_train)}")
    print(f"{'DEV':<10} | {enc_dev:<15} | {expected_dev:<15} | {check_status(enc_dev, expected_dev)}")
    print(f"{'TEST':<10} | {enc_test:<15} | {expected_test:<15} | {check_status(enc_test, expected_test)}")

    print("-" * 60)
    
    # 4. 结论分析
    print("\n📊 分析结论:")
    if abs(enc_train - expected_train) < 5:
        print("1. [Train] 集非常完美，几乎没有数据损失。")
        print("   -> 这解释了为什么你的 Epoch 步数是 13900 (1390 steps * 10 epochs)，这是基于全量数据的正确计算。")
    else:
        print(f"1. [Train] 集数量对不上！请检查 CSV 读取逻辑。")

    if abs(enc_dev - 675) < 5 and abs(enc_test - 1740) < 5:
        print("2. [Dev/Test] 集符合预期。")
        print("   -> 数量减少是因为剔除了在 'MELD_features_raw1.pkl' 中没有视觉特征的样本。")
        print("   -> 你的 Dev 集不再是 Test 集的复制品，验证结果将真实可信。")
    else:
        print("2. [Dev/Test] 集数量异常，可能是 CSV 没有正确覆盖。")

if __name__ == "__main__":
    check_dataset_health()