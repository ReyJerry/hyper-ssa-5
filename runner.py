from model import T5ForConditionalGeneration
from transformers import T5Config
import os
import glob
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AdamW, get_linear_schedule_with_warmup, get_constant_schedule
from io_utils import *
from reader import *
from torch.utils.data import DataLoader
from reporter import Reporter
import time
import copy, numpy
from sklearn import metrics
from labels_map import evaluate_metrics
import scipy.sparse as sp
from collections import Counter
from torch.optim import AdamW

class BaseRunner():
    def __init__(self, cfg):
        self.logger = get_or_create_logger(__name__, cfg.model_dir)
        self.cfg = cfg
        if self.cfg.ckpt is not None:
            self.model_path = self.cfg.ckpt
        else:
            self.model_path = self.cfg.backbone
        
        # Reader Initialization
        if self.cfg.dataset == 'meld' or self.cfg.dataset == 'MELD-dev=test':
            self.reader = MELDReader(self.model_path, self.cfg.data_dir, self.logger, cfg.window_size, self.cfg.batch_size, self.cfg.audio_encoder)
            self.emotion_labels = ['neutral', 'surprise', 'fear', 'sadness', 'joy', 'disgust', 'anger']
            self.sentiment_labels = ['negative', 'neutral', 'positive']
        elif self.cfg.dataset == 'iemocap':
            self.reader = IEMOCAPReader(self.model_path, self.cfg.data_dir, self.logger, cfg.window_size, self.cfg.batch_size, self.cfg.audio_encoder)
            # --- 修复点 1: 修改标签名称以匹配 labels_map.py ---
            # 原: ['neutral', 'frustrated', 'sadness', 'anger', 'excited', 'happiness']
            # 新: 必须与 labels_map.py 中的 keys 完全一致
            self.emotion_labels = ['neutral', 'frustration', 'sadness', 'anger', 'excitement', 'happiness']
            self.sentiment_labels = ['negative', 'neutral', 'positive']
            
        # 构建标签到索引的映射字典 (String -> Int)
        self.label2idx = {label: idx for idx, label in enumerate(self.emotion_labels)}
        self.neutral_idx = self.label2idx.get('neutral', 0)

        self.model = self.load_model()
        
        # # Gradient Checkpointing
        # if hasattr(self.model, "gradient_checkpointing_enable"):
        #      self.logger.info("Enabling Gradient Checkpointing to save memory.")
        #      self.model.gradient_checkpointing_enable()

        self.max_length = self.model.config.n_positions
        self.pad_token = self.reader.pad_token_id
        
        # Class Weights Calculation
        if self.cfg.use_weighted_loss:
            self.class_weights = self.calculate_class_weights().to(self.cfg.device)
            self.logger.info(f"Class Weights Enabled: {self.class_weights}")
        else:
            self.class_weights = None
        
        self.semantic_anchors = self.init_semantic_anchors()

    def calculate_class_weights(self):
        self.logger.info("Calculating class weights based on training data distribution...")
        all_labels_idx = []
        train_data = self.reader.data['train']
        
        # 建立容错映射，处理 reader 数据可能存在的形容词/名词不一致问题
        # 例如数据里是 'frustrated'，但我们要映射到 self.emotion_labels 里的 'frustration'
        map_fix = {
            'frustrated': 'frustration',
            'excited': 'excitement',
            'joyful': 'joy',
            'hap': 'happiness',
            'sad': 'sadness',
            'neu': 'neutral',
            'ang': 'anger',
            'exc': 'excitement',
            'fru': 'frustration'
        }

        for turn_key in train_data:
            for dialog in train_data[turn_key]:
                for utt in dialog:
                    label_str = utt['emotion_label']
                    # 尝试标准化标签
                    if label_str in map_fix:
                        label_str = map_fix[label_str]
                    
                    if label_str in self.label2idx:
                        all_labels_idx.append(self.label2idx[label_str])
                    else:
                        all_labels_idx.append(self.neutral_idx)
        
        counts = Counter(all_labels_idx)
        num_classes = len(self.emotion_labels)
        total_samples = len(all_labels_idx)
        
        weights = torch.ones(num_classes)
        for cls_idx in range(num_classes):
            if cls_idx in counts:
                count = counts[cls_idx]
                w = total_samples / (num_classes * count)
                weights[cls_idx] = w
            else:
                weights[cls_idx] = 1.0
        return weights

    def init_semantic_anchors(self):
        self.logger.info("Initializing Semantic Anchors (Emotion Embeddings)...")
        self.model.eval()
        anchors = []
        with torch.no_grad():
            for label in self.emotion_labels:
                text = f"The emotion is {label}"
                input_ids = self.reader.tokenizer(text, return_tensors='pt').input_ids.to(self.cfg.device)
                outputs = self.model.encoder(input_ids=input_ids)
                emb = outputs.last_hidden_state[:, 0, :] 
                anchors.append(emb)
        return torch.cat(anchors, dim=0)

    def load_model(self, ckpt=None):
        # 1. 确定加载路径
        target_path = ckpt if ckpt is not None else self.model_path
        
        # 判断是加载原始权重还是 Checkpoint
        is_trained_ckpt = "ckpt-epoch" in str(target_path) or self.cfg.run_type == "predict"
            
        # 2. 【关键修正】：手动加载 JSON 以确保自定义参数(gat_config等)不丢失
        # 优先读取实验目录下的 config.json (那是我们在 main.py 里存好的完整版)
        config_file = os.path.join(self.cfg.model_dir, 'config.json')
        if not os.path.exists(config_file):
            config_file = os.path.join(target_path, 'config.json')
        self.logger.info({self.cfg.batch_size})
        self.logger.info(f"Loading full configuration from {config_file}")
        config_dict = load_json(config_file, lower=False)
        
        # 使用 T5Config 封装，并手动将自定义字典塞进去 (防止被过滤)
        config = T5Config.from_pretrained(target_path)
        for k, v in config_dict.items():
            setattr(config, k, v)

        # 【核心修复 1】：词表同步
        if is_trained_ckpt and hasattr(self.reader, 'vocab_size'):
            if config.vocab_size != self.reader.vocab_size:
                config.vocab_size = self.reader.vocab_size
                self.logger.info(f"Synchronized config.vocab_size to {self.reader.vocab_size}")

        # 3. 实例化模型
        # 注意：这里我们传入已经手动补全了自定义属性的 config 对象
        model = T5ForConditionalGeneration.from_pretrained(target_path, config=config, ignore_mismatched_sizes=True)
        
        # 【核心修复 2】：Resize
        model.resize_token_embeddings(self.reader.vocab_size)
        
        # === 【终极防御逻辑】 ===
        if not is_trained_ckpt:
            # 只有在初次训练 (Fresh Train) 时，才执行特殊权重初始化
            self.logger.info("Fresh Train detected: Initializing custom decoder weights from bin...")
            t5_state_dict = torch.load('./pretrained_model/pytorch_model.bin')
            for n, p in model.decoder.named_parameters():
                if "layer.4" in n:
                    name_split = n.split('layer.4')
                    name = 'decoder.' + name_split[0] + 'layer.1' + name_split[1]
                    if name in t5_state_dict:
                        p.data.copy_(t5_state_dict[name].data)
        else:
            self.logger.info("TRAINED CHECKPOINT detected. Skipping weight initialization to protect trained parameters.")
            
        model.to(self.cfg.device)
        return model

    def save_model(self, epoch, optimizer=None, scheduler=None):
        latest_ckpt = "ckpt-epoch{}".format(epoch)
        save_path = os.path.join(self.cfg.model_dir, latest_ckpt)
        self.model.save_pretrained(save_path)
        if optimizer is not None and scheduler is not None:
            training_state = {
                'epoch': epoch,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict()
            }
            torch.save(training_state, os.path.join(save_path, "training_state.bin"))
        self.logger.info(f"Saved model checkpoint to {save_path}")
        checkpoints = sorted(
            glob.glob(os.path.join(self.cfg.model_dir, "ckpt-*")),
            key=os.path.getmtime,
            reverse=True)
        checkpoints_to_be_deleted = checkpoints[self.cfg.max_to_keep_ckpt:]
        for ckpt in checkpoints_to_be_deleted:
            shutil.rmtree(ckpt)
        return save_path

    def get_optimizer_and_scheduler(self, num_traininig_steps_per_epoch, learning_rate, epochs, warmup_ratio, is_freeze=False):
        num_train_steps = (num_traininig_steps_per_epoch *
            epochs) // self.cfg.grad_accum_steps
        if self.cfg.warmup_steps >= 0:
            num_warmup_steps = self.cfg.warmup_steps
        else:
            num_warmup_steps = int(num_train_steps * warmup_ratio)
        self.logger.info("Total training steps = {}, warmup steps = {}".format(
            num_train_steps, num_warmup_steps))
        if is_freeze:
            for name, param in self.model.named_parameters():
                if 'layer.4' not in name and 'layer.3' not in name and '_encoder' not in name and 'hgnn' not in name and '_mapping' not in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        else:
            for name, param in self.model.named_parameters():
                param.requires_grad = True
        optimizer = AdamW(filter(lambda p : p.requires_grad, self.model.parameters()), lr=learning_rate)
        if self.cfg.no_learning_rate_decay:
            scheduler = get_constant_schedule(optimizer)
        else:
            scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_train_steps)
        return optimizer, scheduler

    def count_tokens(self, pred, label, pad_id):
        pred = pred.view(-1)
        label = label.view(-1)
        
        # 1. 生成掩码：只有 label 不为 pad 的地方是 True
        mask = label.ne(pad_id)
        
        # 2. 分母：有效 token 数量 (保持不变)
        num_count = mask.long().sum()
        
        # 3. 分子：预测正确 且 该位置原本就不是 pad
        # (必须加上 & mask，否则模型猜对的 padding 也会被算进去)
        num_correct = (torch.eq(pred, label) & mask).long().sum()
        
        return num_correct, num_count
    # def count_tokens(self, pred, label, pad_id):
    #     pred = pred.view(-1)
    #     label = label.view(-1)
        
    #     # 创建 Mask：非 PAD 的位置为 True
    #     mask = label.ne(pad_id)
        
    #     # 分母：有效 Token 数量
    #     num_count = mask.long().sum()
        
    #     # 分子：预测正确 且 该位置不是 PAD
    #     # 必须加上 & mask，否则预测对的 PAD 也会被算进去
    #     num_correct = (torch.eq(pred, label) & mask).long().sum()
        
    #     return num_correct, num_count

    def add_eos(self, features, is_audio):
        if is_audio:
            eos_id = torch.tensor([self.reader.tokenizer.encode(self.reader.eos_audio)[0]]).to(self.cfg.device)
        else:
            eos_id = torch.tensor([self.reader.tokenizer.encode(self.reader.eos_video)[0]]).to(self.cfg.device)
        eos_embedding = self.model.shared(eos_id)
        for i in range(len(features)):
            if isinstance(features[i], numpy.ndarray) or features[i].device.type == 'cpu':
                features[i] = torch.tensor(features[i], dtype=torch.float).to(self.cfg.device)
            features[i] = torch.cat((features[i], eos_embedding))
        return features
    
    def pad_features(self, features, ty):
        max_len = 0
        masks = []
        audio_prefix_ids = torch.tensor([self.reader.tokenizer.encode(self.reader.bos_audio)[0]]).to(self.cfg.device)
        audio_prefix = self.model.shared(audio_prefix_ids)
        video_prefix_ids = torch.tensor([self.reader.tokenizer.encode(self.reader.bos_video)[0]]).to(self.cfg.device)
        video_prefix = self.model.shared(video_prefix_ids)
        pre_len = 0 if ty == 'text' else len(audio_prefix)
        eos_index = []
        for i in range(len(features)):
            if len(features[i]) + pre_len > self.max_length:
                features[i] = features[i][-self.max_length + pre_len:]
            if ty == 'audio':
                features[i] = torch.cat((audio_prefix, features[i]))
            elif ty == 'video':
                features[i] = torch.cat((video_prefix, features[i]))
            max_len = max(max_len, len(features[i]))
            masks.append([1] * len(features[i]))
            eos_index.append(len(features[i]) - 1)
        for i in range(len(features)):
            if max_len - len(features[i]) == 0 :
                continue
            masks[i] += [0] * (max_len - len(masks[i]))
            pad_ids = torch.tensor([self.reader.pad_token_id] * (max_len - len(features[i]))).to(self.cfg.device)
            pad_embedding = self.model.shared(pad_ids)
            features[i] = torch.cat((features[i], pad_embedding))
        masks = torch.tensor(masks).to(self.cfg.device)
        return torch.stack(features), masks, eos_index

    def pad_sequence(self, seq, max_len):
        if len(seq) > self.max_length:
            return torch.tensor([3] + list(seq)[-self.max_length + 1:])
        return torch.tensor(list(seq) + [self.pad_token]*(min(max_len, self.max_length) - len(seq)))
    
    def pad_batch_sequences(self, sequences):
        max_len = 0
        for seq in sequences:
            max_len = max(max_len, len(seq))
        return [self.pad_sequence(seq, max_len) for seq in sequences]

    def process_batch(self, batch, phase='train'):
        batch = batch[0]
        batch_size = len(batch)
        labels_ids = []
        batch_input_ids = []
        sr_nos = []
        sentiment_token_indexs = []
        emotion_token_indexs = []
        
        # === 新架构返回值容器 ===
        # 存储格式: [Total_Utterances, 5, Hidden_Dim]
        batch_nodes_5x_list = [] 
        # 存储格式: [Total_Utterances] (Int)
        batch_speaker_ids_list = []
        # 存储格式: [Total_Utterances] (Int) - 新增
        batch_emotion_indices_list = [] 
        
        all_class_labels = [] 
        text_history_lengths = []
        
        # 映射字典 (保持不变)
        map_fix = {
            'frustrated': 'frustration', 'excited': 'excitement', 'joyful': 'joy',
            'hap': 'happiness', 'sad': 'sadness', 'neu': 'neutral',
            'ang': 'anger', 'exc': 'excitement', 'fru': 'frustration'
        }

        # --- 1. 文本预处理与编码 (保持原逻辑不变) ---
        for i in range(batch_size):
            text_history = batch[i]['text_history'] 
            raw_label = batch[i]['class_label']
            if raw_label in map_fix: raw_label = map_fix[raw_label]
            all_class_labels.append(raw_label) 
            
            labels_ids.append(batch[i]['label_ids'])
            sr_nos.append(batch[i]['sr_no'])
            sentiment_token_indexs.append(int(batch[i]['sentiment_token_index']))
            emotion_token_indexs.append(int(batch[i]['emotion_token_index']))
            
            input_ids = []
            curr_lengths = []
            for text in text_history:
                input_ids += text
                curr_lengths.append(len(text))
            
            batch_input_ids.append(input_ids)
            text_history_lengths.append(curr_lengths)
            
        batch_input_ids = torch.stack(self.pad_batch_sequences(batch_input_ids))
        batch_text_masks = torch.where(batch_input_ids == self.reader.pad_token_id, 0, 1)
        batch_input_ids = batch_input_ids.to(self.cfg.device)
        batch_text_masks = batch_text_masks.to(self.cfg.device)

        # 调用 T5 Encoder 获取文本特征
        encoder_outputs = self.model(input_ids=batch_input_ids, attention_mask=batch_text_masks, encoder_only=True)
        batch_text_features = encoder_outputs.last_hidden_state
        
        # --- 2. 构建 5-Node 结构 (核心修改) ---
        
        # 动态 Speaker ID 映射 (Batch 内有效)
        batch_speaker_map = {}
        curr_speaker_idx = 0
        
        for i in range(batch_size):
            # A. 提取 Text Nodes (对应每个 Utterance)
            curr_global_features = batch_text_features[i]
            curr_lens = text_history_lengths[i]
            text_indices = []
            cum_len = 0
            max_seq_len = curr_global_features.size(0)
            for l in curr_lens:
                cum_len += l
                idx = min(cum_len - 1, max_seq_len - 1)
                text_indices.append(idx)
            text_indices_tensor = torch.tensor(text_indices).to(self.cfg.device)
            text_nodes = curr_global_features[text_indices_tensor] # [N_utt, Dim]
            
            N_utt = text_nodes.shape[0] # 当前对话的话语数

            # B. 提取 Audio Nodes
            audio_raw = batch[i]['audio_history']
            audio_nodes_list = []
            if self.cfg.use_audio_mode:
                for aud in audio_raw:
                    if isinstance(aud, numpy.ndarray): 
                        aud = torch.tensor(aud, dtype=self.model.dtype)
                    aud = aud.to(self.cfg.device)
                    if aud.numel() == 0 or torch.isnan(aud).any() or torch.isinf(aud).any():
                        mapped_mean = torch.zeros(self.model.model_dim, dtype=self.model.dtype, device=self.cfg.device)
                    else:
                        if aud.dim() == 1: aud = aud.unsqueeze(0)
                        mapped = self.model.audio_mapping(aud) 
                        mapped_mean = mapped.mean(dim=0) 
                    audio_nodes_list.append(mapped_mean)
                audio_nodes = torch.stack(audio_nodes_list) 
            else:
                audio_nodes = torch.zeros_like(text_nodes)

            # C. 提取 Video Nodes
            video_raw = batch[i]['video_history']
            video_nodes_list = []
            if self.cfg.use_video_mode:
                for vid in video_raw:
                    if isinstance(vid, numpy.ndarray): 
                        vid = torch.tensor(vid, dtype=self.model.dtype)
                    vid = vid.to(self.cfg.device)
                    if vid.numel() == 0 or torch.isnan(vid).any() or torch.isinf(vid).any():
                        mapped_mean = torch.zeros(self.model.model_dim, dtype=self.model.dtype, device=self.cfg.device)
                    else:
                        if vid.dim() == 1: vid = vid.unsqueeze(0)
                        mapped = self.model.video_mapping(vid)
                        mapped_mean = mapped.mean(dim=0)
                    video_nodes_list.append(mapped_mean)
                video_nodes = torch.stack(video_nodes_list) 
            else:
                video_nodes = torch.zeros_like(text_nodes)

            # D. 构建 Global History Nodes (v_context)
            global_hist_labels = batch[i]['label_global_history']
            global_hist_indices = []
            for l in global_hist_labels:
                if l in map_fix: l = map_fix[l]
                global_hist_indices.append(self.label2idx.get(l, self.neutral_idx))
            
            global_hist_tensor = torch.tensor(global_hist_indices).to(self.cfg.device)
            global_nodes = F.embedding(global_hist_tensor, self.semantic_anchors) 

            # E. 构建 Self History Nodes (v_self)
            self_hist_labels = batch[i]['label_self_history']
            self_hist_indices = []
            for l in self_hist_labels:
                if l in map_fix: l = map_fix[l]
                self_hist_indices.append(self.label2idx.get(l, self.neutral_idx))
            
            self_hist_tensor = torch.tensor(self_hist_indices).to(self.cfg.device)
            self_nodes = F.embedding(self_hist_tensor, self.semantic_anchors) 

            # F. 堆叠成 5x 节点结构
            dialogue_nodes_5x = torch.stack([
                text_nodes, 
                audio_nodes, 
                video_nodes, 
                global_nodes, 
                self_nodes
            ], dim=1)
            
            batch_nodes_5x_list.append(dialogue_nodes_5x)

            # G. 处理 Speaker IDs
            speaker_names = batch[i]['speaker_history']
            dialogue_spk_ids = []
            for name in speaker_names:
                if name not in batch_speaker_map:
                    batch_speaker_map[name] = curr_speaker_idx
                    curr_speaker_idx += 1
                dialogue_spk_ids.append(batch_speaker_map[name])
            
            batch_speaker_ids_list.extend(dialogue_spk_ids)

            # H. 处理 Emotion Labels (新增：提取窗口内所有话语的真实标签)
            curr_dial_emotion_indices = []
            # 获取 reader 提供的历史标签列表 (List[str])
            raw_labels = batch[i].get('label_history', [])
            
            # 安全检查：确保标签数量与节点数量一致
            # 如果 reader 没有正确生成 label_history 或者长度不匹配，进行防御性填充
            if len(raw_labels) != N_utt:
                # 这种情况理论上不应发生，但为了代码健壮性：
                # 假设只监督最后一个节点(Target)，前面的设为 -1 (Ignore)
                pad_len = N_utt - 1
                # 获取当前样本的 target label 作为最后一个
                target_label = batch[i]['class_label']
                raw_labels = ['neutral'] * pad_len + [target_label] # 占位
                # 或者全设为 -1，只保留最后一个，视需求而定
                # 这里为了简单，假设前文是 neutral (不参与对比) 或者 -1
                # 更好的做法是全 -1，除了最后一个
                # curr_dial_emotion_indices = [-1] * pad_len 
                # 但如果 reader 正常，if 分支不会进
            
            for l_str in raw_labels:
                # 1. 映射修正
                if l_str in map_fix: l_str = map_fix[l_str]
                # 2. 转 Index (找不到则设为 -1，表示不参与 Loss 计算)
                idx = self.label2idx.get(l_str, -1) 
                curr_dial_emotion_indices.append(idx)
            
            # 再次检查长度，强制对齐 (防止上面逻辑有漏洞)
            if len(curr_dial_emotion_indices) < N_utt:
                curr_dial_emotion_indices += [-1] * (N_utt - len(curr_dial_emotion_indices))
            elif len(curr_dial_emotion_indices) > N_utt:
                curr_dial_emotion_indices = curr_dial_emotion_indices[-N_utt:] # 截取后半部分
                
            batch_emotion_indices_list.extend(curr_dial_emotion_indices)

        # --- 3. 整合 Batch 数据 ---
        # 拼接所有对话的节点 -> [Total_Batch_Utterances, 5, Dim]
        batch_nodes_5x = torch.cat(batch_nodes_5x_list, dim=0)
        
        # 转换 Speaker IDs -> [Total_Batch_Utterances]
        batch_speaker_ids = torch.tensor(batch_speaker_ids_list, dtype=torch.long).to(self.cfg.device)

        # 转换 Emotion IDs -> [Total_Batch_Utterances]
        batch_emotion_ids = torch.tensor(batch_emotion_indices_list, dtype=torch.long).to(self.cfg.device)

        # === Debug: NaN 检查哨卡 ===
        if torch.isnan(batch_nodes_5x).any() or torch.isinf(batch_nodes_5x).any():
            print("!!!!!!! 警报：输入 HGAT 的 nodes_5x 含有 NaN/Inf !!!!!!!")
            for k, name in enumerate(['Text', 'Audio', 'Video', 'Global', 'Self']):
                if torch.isnan(batch_nodes_5x[:, k, :]).any():
                    print(f" -> 罪魁祸首是: {name} 节点")
            raise ValueError("Input Data Corruption Detected!")
        # ============================

        # 返回值增加 batch_emotion_ids
        return batch_nodes_5x, batch_speaker_ids, batch_emotion_ids, encoder_outputs, batch_text_masks, labels_ids, all_class_labels, sr_nos, sentiment_token_indexs, emotion_token_indexs, batch_input_ids

    def train(self):
        num_training_steps_per_epoch = self.reader.train_steps
        switch_point_idx = self.cfg.epochs // 2
        start_epoch = 1
        optimizer = None
        scheduler = None
        loaded_state = None

        # 获取 Loss 配置 flag
        use_focal = getattr(self.cfg, 'use_focal_loss', False)
        use_weighted = getattr(self.cfg, 'use_weighted_loss', False)

        # 获取辅助 Loss 的权重参数 (从 config 中读取，默认为 0.1)
        w_proto = getattr(self.cfg, 'proto_w', 0.1)
        w_struct = getattr(self.cfg, 'struct_w', 0.1)

        if self.cfg.ckpt:
            state_path = os.path.join(self.cfg.ckpt, "training_state.bin")
            if os.path.exists(state_path):
                self.logger.info(f"Found training state at {state_path}, resuming training...")
                loaded_state = torch.load(state_path, map_location=self.cfg.device)
                start_epoch = loaded_state['epoch'] + 1
            else:
                self.logger.info(f"No training_state.bin found, starting from weights only.")
        
        if (start_epoch - 1) > switch_point_idx:
             remaining_epochs = self.cfg.epochs - (start_epoch - 1)
             optimizer, scheduler = self.get_optimizer_and_scheduler(
                num_training_steps_per_epoch, self.cfg.learning_rate, remaining_epochs, self.cfg.warmup_ratio, False)
        elif (start_epoch - 1) == switch_point_idx:
             stage2_epochs = self.cfg.epochs - switch_point_idx
             optimizer, scheduler = self.get_optimizer_and_scheduler(
                num_training_steps_per_epoch, self.cfg.learning_rate, stage2_epochs, self.cfg.warmup_ratio, False)
        else:
            is_freeze_stage_1 = True
            if self.cfg.dataset in ['mustard', 'memotion', 'mosei']:
                is_freeze_stage_1 = True if (self.cfg.use_audio_mode or self.cfg.use_video_mode) else False
            optimizer, scheduler = self.get_optimizer_and_scheduler(
                        num_training_steps_per_epoch, self.cfg.s_learning_rate, self.cfg.epochs // 2, self.cfg.warmup_ratio, is_freeze_stage_1)
        
        if loaded_state:
            try:
                optimizer.load_state_dict(loaded_state['optimizer_state_dict'])
                scheduler.load_state_dict(loaded_state['scheduler_state_dict'])
                self.logger.info("Successfully resumed optimizer and scheduler state.")
            except ValueError as e:
                self.logger.warning(f"Warning: Failed to load optimizer state ({e}). Proceeding with FRESH optimizer.")
            except Exception as e:
                self.logger.warning(f"Warning: Unexpected error loading optimizer: {e}. Proceeding with FRESH optimizer.")

        reporter = Reporter(self.cfg.log_frequency, self.logger)

        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(self.cfg.device)

        for epoch in (range(start_epoch, self.cfg.epochs + 1)):
            if (epoch - 1) == switch_point_idx:
                self.logger.info("Switching to Stage 2 training...")
                torch.cuda.empty_cache()
                stage2_epochs = self.cfg.epochs - switch_point_idx
                optimizer, scheduler = self.get_optimizer_and_scheduler(
                    num_training_steps_per_epoch, self.cfg.learning_rate, stage2_epochs, self.cfg.warmup_ratio, False)

            self.model.train()
            self.model.zero_grad()
            step = 0

            for batch in self.reader.get_data_iterator(self.reader.data['train'], shuffle=True, batch_size=self.cfg.batch_size):
                start_time = time.time()
                
                # === 修改点 1: 解包返回值，新增 batch_emotion_ids ===
                # 注意：这里的解包顺序必须和你 runner.py 中 process_batch 的返回顺序完全一致
                # 假设 process_batch 返回: batch_nodes_5x, batch_speaker_ids, batch_emotion_ids, encoder_outputs, ...
                batch_nodes_5x, batch_speaker_ids, batch_emotion_ids, batch_text_features, batch_text_masks, labels_ids, all_class_labels, _, _, emotion_token_indexs, _ = self.process_batch(batch, phase='train')

                # === 修改点 2: 调用 HGNN 并传入 emotion_labels 以计算辅助 Loss ===
                # self.model.hgnn 现在返回 (enhanced_features, aux_loss_dict)
                enhanced_nodes_flat, aux_losses = self.model.hgnn(
                    batch_nodes_5x, 
                    batch_speaker_ids, 
                    emotion_labels=batch_emotion_ids # 传入标签用于对比学习和结构监督
                )

                # === 还原 Batch 结构 (保持不变) ===
                raw_batch = batch[0] 
                split_sections = [len(sample['text_history']) for sample in raw_batch]
                
                enhanced_nodes_list = torch.split(enhanced_nodes_flat, split_sections, dim=0)
                batch_multi_features, batch_multi_masks, _ = self.pad_features(list(enhanced_nodes_list), 'text')
                
                labels_ids = torch.stack(self.pad_batch_sequences(labels_ids)).to(self.cfg.device)

                # === 准备 Batch 样本权重 (保持不变) ===
                batch_sample_weights = None
                if (use_focal or use_weighted) and self.class_weights is not None:
                    sample_labels_idx = []
                    map_fix = {
                            # Standard
                            'frustrated': 'frustration', 'excited': 'excitement', 'joyful': 'joy',
                            'hap': 'happiness', 'sad': 'sadness', 'neu': 'neutral',
                            'ang': 'anger', 'exc': 'excitement', 'fru': 'frustration',
                            'sur': 'surprise', 'dis': 'disgust', 'fea': 'fear',
                            
                            # Adjectives / Variants
                            'angry': 'anger', 'annoyed': 'anger',
                            'disgusted': 'disgust',
                            'fearful': 'fear', 'scared': 'fear',
                            'happy': 'happiness', 'glad': 'happiness',
                            'sad': 'sadness', 'depressed': 'sadness',
                            'surprised': 'surprise', 'shocked': 'surprise',
                            'neutral': 'neutral', 'calm': 'neutral',
                            'frustrating': 'frustration',
                            'exciting': 'excitement'
                        }

                    for l in all_class_labels:
                        if l in map_fix: l = map_fix[l]
                        sample_labels_idx.append(self.label2idx.get(l, self.neutral_idx))
                    
                    sample_labels = torch.tensor(sample_labels_idx).to(self.cfg.device)
                    batch_sample_weights = self.class_weights[sample_labels]

                # === 传入 Model 计算主任务 Loss (CrossEntropy / Focal) ===
                outputs = self.model(
                    encoder_outputs=batch_text_features,
                    attention_mask=batch_text_masks,
                    audio_hidden_states=batch_multi_features,
                    audio_attention_mask=batch_multi_masks,
                    labels=labels_ids,
                    return_dict=True,
                    emotion_token_indexs=torch.tensor(emotion_token_indexs).to(self.cfg.device),
                    use_focal_loss=use_focal,
                    use_weighted_loss=use_weighted,
                    class_weights=batch_sample_weights,
                    focal_loss_weight=self.cfg.focal_weight
                )
                
                # === 修改点 3: 合并 Loss ===
                main_loss = outputs.loss
                total_loss = main_loss

                # 累加辅助 Loss (Prototype Loss + Structure Loss)
                if 'proto' in aux_losses:
                    total_loss += w_proto * aux_losses['proto']
                if 'struct' in aux_losses:
                    total_loss += w_struct * aux_losses['struct']

                # 计算 Metrics (仅使用生成任务的 Loss 用于 logging，避免数值漂移)
                pred = torch.argmax(outputs[1], dim=-1)
                num_resp_correct, num_resp_count = self.count_tokens(pred, labels_ids, pad_id=self.reader.pad_token_id)
                
                # 在 Log 中可以记录 total_loss，也可以只记录 main_loss，这里记录 main_loss 以便观察 PPL
                step_outputs = {
                    "loss": main_loss.item()* num_resp_count.item(),  # <--- 关键修改：乘回去
                    "correct": num_resp_correct.item(), 
                    "count": num_resp_count.item()
                }

                # === Backward (使用 Total Loss) ===
                if self.cfg.grad_accum_steps > 1:
                    total_loss = total_loss / self.cfg.grad_accum_steps

                total_loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)

                if (step + 1) % self.cfg.grad_accum_steps == 0:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    lr = scheduler.get_last_lr()[0]
                    if reporter is not None:
                        reporter.step(start_time, lr, step_outputs)
                step += 1

            self.logger.info("done {}/{} epoch".format(epoch, self.cfg.epochs))
            self.save_model(epoch, optimizer, scheduler)
            if not self.cfg.no_validation:
                self.validation()

    def validation(self):
        self.model.eval()
        reporter = Reporter(1000000, self.logger)
        all_loss = 0.0
        
        # 获取 Loss 配置
        use_focal = getattr(self.cfg, 'use_focal_loss', False)
        use_weighted = getattr(self.cfg, 'use_weighted_loss', False)
        
        # === 修复 1: 定义 data_type ===
        data_type = 'dev'

        for batch in self.reader.get_data_iterator(self.reader.data[data_type], batch_size=self.cfg.batch_size):
            start_time = time.time()
            with torch.no_grad():
                # 解包
                batch_nodes_5x, batch_speaker_ids, batch_emotion_ids, batch_text_features, batch_text_masks, labels_ids, all_class_labels, _, _, emotion_token_indexs, _ = self.process_batch(batch, phase='test')
                
                # === 修改点 2: 调用 HGNN (不需要传 emotion_labels) ===
                # 在 eval 模式下，aux_losses 会是空字典 {}
                enhanced_nodes_flat, _ = self.model.hgnn(batch_nodes_5x, batch_speaker_ids)

                # 还原与 Padding
                raw_batch = batch[0]
                split_sections = [len(sample['text_history']) for sample in raw_batch]
                enhanced_nodes_list = torch.split(enhanced_nodes_flat, split_sections, dim=0)
                
                batch_multi_features, batch_multi_masks, _ = self.pad_features(list(enhanced_nodes_list), 'text')
                labels_ids = torch.stack(self.pad_batch_sequences(labels_ids)).to(self.cfg.device)
                
                # 权重
                batch_sample_weights = None
                if (use_focal or use_weighted) and self.class_weights is not None:
                    sample_labels_idx = []
                    map_fix = {
                                # Standard
                                'frustrated': 'frustration', 'excited': 'excitement', 'joyful': 'joy',
                                'hap': 'happiness', 'sad': 'sadness', 'neu': 'neutral',
                                'ang': 'anger', 'exc': 'excitement', 'fru': 'frustration',
                                'sur': 'surprise', 'dis': 'disgust', 'fea': 'fear',
                                
                                # Adjectives / Variants
                                'angry': 'anger', 'annoyed': 'anger',
                                'disgusted': 'disgust',
                                'fearful': 'fear', 'scared': 'fear',
                                'happy': 'happiness', 'glad': 'happiness',
                                'sad': 'sadness', 'depressed': 'sadness',
                                'surprised': 'surprise', 'shocked': 'surprise',
                                'neutral': 'neutral', 'calm': 'neutral',
                                'frustrating': 'frustration',
                                'exciting': 'excitement'
                            }

                    for l in all_class_labels:
                        if l in map_fix: l = map_fix[l]
                        sample_labels_idx.append(self.label2idx.get(l, self.neutral_idx))
                    sample_labels = torch.tensor(sample_labels_idx).to(self.cfg.device)
                    batch_sample_weights = self.class_weights[sample_labels]

                # 前向传播
                outputs = self.model(
                    encoder_outputs=batch_text_features,
                    attention_mask=batch_text_masks,
                    audio_hidden_states=batch_multi_features,
                    audio_attention_mask=batch_multi_masks,
                    labels=labels_ids,
                    return_dict=True,
                    emotion_token_indexs=torch.tensor(emotion_token_indexs).to(self.cfg.device),
                    use_focal_loss=use_focal,
                    use_weighted_loss=use_weighted,
                    class_weights=batch_sample_weights,
                    focal_loss_weight=self.cfg.focal_weight
                )
                
                # === 修复 2: 显式属性访问 ===
                loss = outputs.loss
                logits = outputs.logits
                
                pred = torch.argmax(logits, dim=-1)
                num_resp_correct, num_resp_count = self.count_tokens(pred, labels_ids, pad_id=self.reader.pad_token_id)
                all_loss += loss.item()
                step_outputs = {
                    "loss": loss.item()* num_resp_count.item(),  # <--- 关键修改：乘回去
                    "correct": num_resp_correct.item(), 
                    "count": num_resp_count.item()
                }
                reporter.step(start_time, lr=None, step_outputs=step_outputs, is_train=False)
        
        reporter.info_stats("dev")
        return all_loss

    def predict(self):
        self.model.eval()
        early_stopping = True if self.cfg.beam_size > 1 else False
        predict_res = {}

        # === 1. 增强版标签映射与纠错字典 ===
        map_fix = {
            # Standard
            'frustrated': 'frustration', 'excited': 'excitement', 'joyful': 'joy',
            'hap': 'happiness', 'sad': 'sadness', 'neu': 'neutral',
            'ang': 'anger', 'exc': 'excitement', 'fru': 'frustration',
            'sur': 'surprise', 'dis': 'disgust', 'fea': 'fear',
            
            # Adjectives / Variants
            'angry': 'anger', 'annoyed': 'anger',
            'disgusted': 'disgust',
            'fearful': 'fear', 'scared': 'fear',
            'happy': 'happiness', 'glad': 'happiness',
            'sad': 'sadness', 'depressed': 'sadness',
            'surprised': 'surprise', 'shocked': 'surprise',
            'neutral': 'neutral', 'calm': 'neutral',
            'frustrating': 'frustration',
            'exciting': 'excitement'
        }

        # 2. 遍历测试集
        for batch in self.reader.get_data_iterator(self.reader.data['test'], batch_size=self.cfg.test_batch_size, shuffle=False):
             with torch.no_grad():
                # === 修复点 1: 正确解包所有需要的变量 ===
                # process_batch 返回 11 个值，请严格对应顺序
                (batch_nodes_5x, 
                 batch_speaker_ids, 
                 batch_emotion_ids, 
                 batch_text_features, 
                 batch_text_masks, 
                 labels_ids, 
                 all_class_labels, 
                 sr_nos,                # <--- 之前被丢弃了 (_)，必须接住
                 sentiment_token_indexs, 
                 emotion_token_indexs,  # <--- 之前解包名
                 input_ids_log          # <--- 之前被丢弃了 (_)，这里对应 batch_input_ids
                 ) = self.process_batch(batch, phase='test')
                
                # 图推理
                # 注意：predict 阶段我们不需要计算 Loss，所以只取第一个返回值
                enhanced_nodes_flat, _ = self.model.hgnn(batch_nodes_5x, batch_speaker_ids)

                # 还原 Batch
                raw_batch = batch[0]
                split_sections = [len(sample['text_history']) for sample in raw_batch]
                enhanced_nodes_list = torch.split(enhanced_nodes_flat, split_sections, dim=0)
                
                # Padding
                batch_multi_features, batch_multi_masks, _ = self.pad_features(list(enhanced_nodes_list), 'text')

                # 生成
                outputs = self.model.generate(
                    encoder_outputs=batch_text_features,
                    attention_mask=batch_text_masks,
                    audio_hidden_states=batch_multi_features,
                    audio_attention_mask=batch_multi_masks,
                    max_length=50, 
                    do_sample=self.cfg.do_sample,
                    num_beams=self.cfg.beam_size,
                    early_stopping=early_stopping,
                    temperature=self.cfg.temperature,
                    return_dict_in_generate=True
                )
                
                gen_seqs = outputs.sequences.cpu().numpy().tolist()

                # === 解析生成结果 ===
                for i in range(len(batch[0])):
                    curr_out = gen_seqs[i][1:] # 去掉 BOS
                    if self.reader.eos_token_id in curr_out:
                        curr_out = curr_out[:curr_out.index(self.reader.eos_token_id)]
                    
                    gen_text_str = self.reader.tokenizer.decode(curr_out, skip_special_tokens=True)
                    
                    # 存入原始生成文本
                    # === 修复点 2: 此时 sr_nos 和 input_ids_log 已经定义 ===
                    predict_res[sr_nos[i]] = {
                        'input_ids': self.reader.tokenizer.decode(input_ids_log[i], skip_special_tokens=True),
                        'resp': self.reader.tokenizer.decode(labels_ids[i], skip_special_tokens=True),
                        'resp_gen': gen_text_str
                    }

                    # === 增强启发式解析 ===
                    emotion_pred = 'neutral' 
                    sentiment_pred = 'neutral'
                    
                    gen_text_lower = gen_text_str.lower().strip()
                    
                    # 策略 1: 精确/映射匹配
                    sorted_keys = sorted(map_fix.keys(), key=len, reverse=True)
                    found_match = False
                    for k in sorted_keys:
                        if k in gen_text_lower:
                            emotion_pred = map_fix[k]
                            found_match = True
                            break 
                    
                    # 策略 2: 标准标签匹配
                    if not found_match:
                        for label in self.emotion_labels:
                            if label in gen_text_lower:
                                emotion_pred = label
                                break

                    # 极性解析
                    for label in self.sentiment_labels:
                        if label in gen_text_lower:
                            sentiment_pred = label
                            break

                    predict_res[sr_nos[i]]['emotion_pred'] = emotion_pred
                    predict_res[sr_nos[i]]['sentiment_pred'] = sentiment_pred
                    
                    # === 获取 GT 标签 (精准获取) ===
                    try:
                        # === 修复点 3: 使用正确的变量名 emotion_token_indexs ===
                        # 你的代码里写的是 emotion_idx[i]，但解包出来的是 emotion_token_indexs
                        e_idx = emotion_token_indexs[i] 
                        
                        if e_idx < len(labels_ids[i]):
                            gt_emo_id = labels_ids[i][e_idx]
                            emotion_label_gt = self.reader.tokenizer.decode([gt_emo_id], skip_special_tokens=True)
                        else:
                            emotion_label_gt = 'neutral'

                        if emotion_label_gt in map_fix: emotion_label_gt = map_fix[emotion_label_gt]
                        
                        predict_res[sr_nos[i]]['emotion_label'] = emotion_label_gt
                        
                    except Exception as e:
                        self.logger.warning(f"Error parsing GT label for sample {sr_nos[i]}: {e}")
                        predict_res[sr_nos[i]]['emotion_label'] = 'neutral'

        # 3. 保存与评估
        if self.cfg.output:
            save_json(predict_res, os.path.join(self.cfg.ckpt, self.cfg.output))

        y_true_list = []
        y_pred_list = []
        
        for k, v in predict_res.items():
            y_true_list.append(v['emotion_label'])
            y_pred_list.append(v['emotion_pred'])
        
        # 计算指标
        f1_weighted = metrics.f1_score(y_true_list, y_pred_list, average='weighted', labels=self.emotion_labels)
        accuracy = metrics.accuracy_score(y_true_list, y_pred_list)
        combined_score = f1_weighted + accuracy
        
        self.logger.info(f"Prediction Complete -> Acc: {accuracy:.4f}, F1: {f1_weighted:.4f}, Combined: {combined_score:.4f}")
        
        score_file_path = os.path.join(self.cfg.ckpt, "eval_result.json")
        save_json({
            "f1_weighted": f1_weighted,
            "accuracy": accuracy,
            "combined_score": combined_score 
        }, score_file_path)
    
    # === 新增辅助函数：从邻接矩阵 g 解析 Speaker ID ===
    def _get_speaker_ids_from_g(self, g_matrix):
        """
        g_matrix: [N, N] numpy array or list list.
        g[i][j] > 0 means i and j are the same speaker.
        Returns: list of speaker_ids [0, 1, 0, 2...]
        """
        N = len(g_matrix)
        speaker_ids = [-1] * N
        current_id = 0
        
        for i in range(N):
            if speaker_ids[i] == -1:
                speaker_ids[i] = current_id
                # 寻找所有同 speaker 的节点
                for j in range(i + 1, N):
                    # 检查连接性 (阈值判断，因为原逻辑有 exp 操作)
                    # 原 reader: g[i][j] = 1 + np.exp(j - i)
                    if g_matrix[i][j] > 0 or g_matrix[j][i] > 0:
                        speaker_ids[j] = current_id
                current_id += 1
        return speaker_ids