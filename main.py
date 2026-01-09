import random

import torch, os
import numpy as np
import gc

from config import get_config
from runner import BaseRunner
import shutil # <--- 必须导入 shutil 用于删除文件夹
import json   # <--- 导入 json 用于读取分数
from io_utils import get_or_create_logger
from io_utils import load_json, save_json
from config import CONFIGURATION_FILE_NAME
import subprocess
from preprocess import MeldPreprocess, IEMOCAPPreprocess

logger = get_or_create_logger(__name__)

def main():
    torch.autograd.set_detect_anomaly(True)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:1024'

    """ main function """
    cfg = get_config()

    mode = 't'
    if cfg.use_audio_mode:
        mode += 'a'
    if cfg.use_video_mode:
        mode += 'v'
    if cfg.use_gat:
        arg_gat = cfg.gat
    else:
        arg_gat = 'NO'
    if cfg.structured_label:
        arg_label = 'structured'
    elif cfg.emotion_first:
        arg_label = 'es'
    else:
        arg_label = 'se'
    emotion_constract = ""
    if cfg.no_emotion_constract:
        emotion_constract = "-no_econt"
    semantic_constract = ""
    if cfg.no_semantic_constract:
        semantic_constract = "-no_scont"
    use_relation = ""
    if cfg.no_use_relation:
        use_relation = "-no_relation"
    

    # === 修改点：在文件夹命名中加入 K 值 (imp{}) ===
    cfg.model_dir = "{}-ws{}-epoch{}-gat{}-imp{}-fw{}-pw{}-sw{}-h1{}-h2{}-slr{}-lr{}-wr{}-bs{}-{}-{}-{}-cW{}{}{}{}".format(
                                                                        cfg.dataset,
                                                                        cfg.window_size, 
                                                                        cfg.epochs, 
                                                                        arg_gat,
                                                                        cfg.num_implicit_edges, # <--- 新增这一行
                                                                        cfg.focal_weight,
                                                                        cfg.proto_w,
                                                                        cfg.struct_w,
                                                                        cfg.num_heads1,
                                                                        cfg.num_heads2,
                                                                        cfg.s_learning_rate, 
                                                                        cfg.learning_rate,
                                                                        cfg.warmup_ratio,
                                                                        cfg.batch_size,
                                                                        mode,
                                                                        arg_label,
                                                                        cfg.audio_encoder,
                                                                        cfg.con_w,
                                                                        emotion_constract,
                                                                        semantic_constract,
                                                                        use_relation)
    
    # ===== 新增：支持基础输出目录 =====
    if cfg.base_output_dir:
        cfg.model_dir = os.path.join(cfg.base_output_dir, cfg.model_dir)
    # =================================

    if cfg.dataset == 'meld':
        cfg.data_dir = './MELD'
    elif cfg.dataset == 'MELD-dev=test':
        cfg.data_dir = './MELD-dev=test'
        print("MELD-dev=test")
    elif cfg.dataset == 'iemocap':
        cfg.data_dir = './IEMOCAP'
    if not os.path.exists(cfg.model_dir):
        os.makedirs(cfg.model_dir)
        save_json(vars(cfg), os.path.join(
            cfg.model_dir, CONFIGURATION_FILE_NAME))

    t5_config = load_json(os.path.join(cfg.backbone, 'config.json'), lower=False)

    d_model = t5_config.get('d_model', 768)
    
    # === GAT/HGNN Config Update ===
    # --- 新增：确保 gat_config 字典存在 ---
    if 'gat_config' not in t5_config:
        t5_config['gat_config'] = {}
    # ------------------------------------
    t5_config['gat_config']['num_of_layers'] = cfg.gat
    t5_config['gat_config']['num_heads_per_layer'] = [12] * cfg.gat
    # t5_config['gat_config']['num_features_per_layer'] = [64] * (cfg.gat + 1)
    t5_config['gat_config']['num_features_per_layer'] = [d_model] * (cfg.gat + 1)

    # --- 关键补全：添加 dropout 和 skip connection 标志 ---
    t5_config['gat_config']['dropout'] = 0.1 # 或者使用你希望的默认值
    t5_config['gat_config']['add_skip_connection'] = True 
    # --------------------------------------------------
    
    # === 新增：Edge Relation Config Update ===
    # 确保 edge_r_config 存在，并设置 num_implicit_edges
    if 'edge_r_config' not in t5_config:
        t5_config['edge_r_config'] = {}
        
    # 设置隐式超边数量
    t5_config['edge_r_config']['num_implicit_edges'] = cfg.num_implicit_edges
    
    # 确保 in_features 存在 (T5-base 默认为 768)，如果 config.json 里没有就加上
    if 'in_features' not in t5_config['edge_r_config']:
        t5_config['edge_r_config']['in_features'] = t5_config.get('d_model', 768)
        
    # 确保 alpha 存在 (如果原 Edge_Relation 用到了)
    if 'alpha' not in t5_config['edge_r_config']:
        t5_config['edge_r_config']['alpha'] = 0.2
    
    # 设置 output_features (Implicit Generator 内部可能用作中间维度，或者用 in_features 替代)
    if 'out_features' not in t5_config['edge_r_config']:
        t5_config['edge_r_config']['out_features'] = 64 # 或者其他合适的值
    # ==========================================

    t5_config['is_multi_decoder'] = False
    t5_config['use_audio_mode'] = cfg.use_audio_mode
    t5_config['use_video_mode'] = cfg.use_video_mode
    t5_config['is_mosei'] = (cfg.dataset == 'mosei')
    t5_config['use_gat'] = cfg.use_gat
    if cfg.dataset == 'meld':
        t5_config['audio_dim'] = 300
    elif cfg.dataset == 'MELD-dev=test':
        t5_config['audio_dim'] = 384
    else:
        t5_config['audio_dim'] = 1582

    # save_json(t5_config, os.path.join(cfg.backbone, 'config.json'))
    save_json(t5_config, os.path.join(cfg.model_dir, 'config.json'))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_gpus = min(torch.cuda.device_count(), cfg.num_gpus)

    setattr(cfg, "device", device)
    setattr(cfg, "num_gpus", 1)

    logger.info("Device: %s (the number of GPUs: %d)", str(device), num_gpus)

    if cfg.seed > 0:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)

        logger.info("Set random seed to %d", cfg.seed)

        
    runner = BaseRunner(cfg)

    if cfg.run_type == "train":
        runner.train()
        del runner
        torch.cuda.empty_cache()
        gc.collect() 
        
        logger.info("Training finished. Starting Evaluation and Cleanup (Criteria: Acc + F1)...")

        cmd = "python main.py -run_type predict -ckpt {} -output predict_real.json -test_batch_size {}"
        
        best_score = -1.0  # 初始化最佳综合分数
        best_ckpt_path = None
        
        # 遍历后半程 epoch
        for i in range(cfg.epochs // 2 + 1, cfg.epochs + 1, 1):
            ckpt_path = os.path.join(cfg.model_dir, "ckpt-epoch" + str(i))
            
            if not os.path.exists(ckpt_path):
                continue
            
            # 运行预测
            subprocess.run(cmd.format(ckpt_path, cfg.test_batch_size, cfg.dataset), shell=True)
            
            # 读取分数
            score_file = os.path.join(ckpt_path, "eval_result.json")
            current_combined = 0.0
            current_detail = ""
            
            if os.path.exists(score_file):
                with open(score_file, 'r') as f:
                    data = json.load(f)
                    # === 获取 Acc + F1 ===
                    current_combined = data.get("combined_score", 0.0)
                    acc = data.get("accuracy", 0.0)
                    f1 = data.get("f1_weighted", 0.0)
                    current_detail = f"(Acc: {acc:.4f} + F1: {f1:.4f})"
            else:
                logger.warning(f"Score file missing for {ckpt_path}, skipping deletion.")
                continue 
            
            logger.info(f"Epoch {i} Score: {current_combined:.4f} {current_detail} vs Best: {best_score:.4f}")

            # === 比较逻辑：Acc + F1 ===
            if current_combined > best_score:
                # 发现更好的模型
                if best_ckpt_path is not None and os.path.exists(best_ckpt_path):
                    logger.info(f"Removing previous best: {best_ckpt_path}")
                    try:
                        shutil.rmtree(best_ckpt_path)
                    except Exception as e:
                        logger.error(f"Failed to delete {best_ckpt_path}: {e}")

                best_score = current_combined
                best_ckpt_path = ckpt_path
                logger.info(f"New Best Model Found! Keeping: {ckpt_path}")
                
            else:
                # 当前模型不如最佳模型，删除
                logger.info(f"Deleting suboptimal checkpoint: {ckpt_path}")
                try:
                    shutil.rmtree(ckpt_path)
                except Exception as e:
                    logger.error(f"Failed to delete {ckpt_path}: {e}")
        
        logger.info("-" * 50)
        logger.info(f"Evaluation Complete. Only the best model is kept.")
        logger.info(f"Final Best Checkpoint: {best_ckpt_path}")
        logger.info(f"Final Best Score (Acc+F1): {best_score:.4f}")
        logger.info("-" * 50)

    else:
        runner.predict()

if __name__ == "__main__":
    main()