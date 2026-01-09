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

class BaseRunner():
    def __init__(self, cfg):
        self.logger = get_or_create_logger(__name__, cfg.model_dir)
        self.cfg = cfg
        if self.cfg.ckpt is not None:
            self.model_path = self.cfg.ckpt
        else:
            self.model_path = self.cfg.backbone
        
        # Reader Initialization
        if self.cfg.dataset == 'meld':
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
        target_path = self.model_path if ckpt is None else ckpt
        self.logger.info("Load model from {}".format(self.model_path if ckpt is None else ckpt))
        model_wrapper = T5ForConditionalGeneration

        # === 修改开始 ===
        # 1. 优先尝试从当前实验目录加载配置 (因为我们在 main.py 里把修改后的 config 存到了 model_dir)
        # 如果是 resume 训练 (ckpt != None)，ckpt 目录里本身就有 config.json，也是对的
        config_path = ckpt if ckpt else self.cfg.model_dir
        
        # 加载配置对象
        try:
            config = T5Config.from_pretrained(config_path)
            self.logger.info(f"Loaded specific configuration from {config_path}")
        except OSError:
            # 如果实验目录下没有(极少情况)，回退到原始路径
            self.logger.warning(f"Config not found in {config_path}, falling back to {self.model_path}")
            config = T5Config.from_pretrained(self.model_path)

        # 2. 将配置对象传给 from_pretrained
        # 这样模型加载权重用 target_path，但结构配置用我们的 config
        model = model_wrapper.from_pretrained(target_path, config=config, ignore_mismatched_sizes=True)
        # === 修改结束 ===

        # config_path = ckpt if ckpt else self.cfg.model_dir
        # model = model_wrapper.from_pretrained(self.model_path if ckpt is None else ckpt, ignore_mismatched_sizes=True)
        model.resize_token_embeddings(self.reader.vocab_size)
        t5_state_dict=torch.load('./pretrained_model/pytorch_model.bin')
        for n,p in model.decoder.named_parameters():
            if "layer.4" in n:
                name_split = n.split('layer.4')
                name = 'decoder.' + name_split[0] + 'layer.1' + name_split[1]
                if name in t5_state_dict:
                    p.data.copy_(t5_state_dict[name].data)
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
        num_count = label.ne(pad_id).long().sum()
        num_correct = torch.eq(pred, label).long().sum()
        return num_correct, num_count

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
        batch_all_nodes = [] 
        batch_H_inj = []     
        all_class_labels = [] 
        text_history_lengths = []
        
        # 映射字典
        map_fix = {
            'frustrated': 'frustration', 'excited': 'excitement', 'joyful': 'joy',
            'hap': 'happiness', 'sad': 'sadness', 'neu': 'neutral',
            'ang': 'anger', 'exc': 'excitement', 'fru': 'frustration'
        }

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

        encoder_outputs = self.model(input_ids=batch_input_ids, attention_mask=batch_text_masks, encoder_only=True)
        batch_text_features = encoder_outputs.last_hidden_state
        
        for i in range(batch_size):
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
            text_nodes = curr_global_features[text_indices_tensor]
            N = text_nodes.shape[0]
            
            # === 修复点 1: Audio 处理 ===
            audio_raw = batch[i]['audio_history']
            audio_nodes = []
            if self.cfg.use_audio_mode:
                for aud in audio_raw:
                    # 1. 如果是 Numpy，先转 Tensor
                    if isinstance(aud, numpy.ndarray): 
                        aud = torch.tensor(aud, dtype=self.model.dtype)
                    # 2. 【关键修复】无论原来在哪里，强制移动到 GPU
                    aud = aud.to(self.cfg.device)
                    
                    if aud.dim() == 1: aud = aud.unsqueeze(0)
                    mapped = self.model.audio_mapping(aud) 
                    audio_nodes.append(mapped.mean(dim=0)) 
                audio_nodes = torch.stack(audio_nodes) 
            else:
                audio_nodes = torch.zeros_like(text_nodes)

            # === 修复点 2: Video 处理 ===
            video_raw = batch[i]['video_history']
            video_nodes = []
            if self.cfg.use_video_mode:
                for vid in video_raw:
                    # 1. 如果是 Numpy，先转 Tensor
                    if isinstance(vid, numpy.ndarray): 
                        vid = torch.tensor(vid, dtype=self.model.dtype)
                    # 2. 【关键修复】无论原来在哪里，强制移动到 GPU
                    vid = vid.to(self.cfg.device)
                    
                    if vid.dim() == 1: vid = vid.unsqueeze(0)
                    mapped = self.model.video_mapping(vid)
                    video_nodes.append(mapped.mean(dim=0))
                video_nodes = torch.stack(video_nodes)
            else:
                video_nodes = torch.zeros_like(text_nodes)

            history_nodes = torch.zeros_like(text_nodes)
            current_label_strs = batch[i]['label_history']
            label_indices = []
            for l in current_label_strs:
                if l in map_fix: l = map_fix[l]
                label_indices.append(self.label2idx.get(l, self.neutral_idx))
                
            label_indices_tensor = torch.tensor(label_indices).to(self.cfg.device)
            label_embs = F.embedding(label_indices_tensor, self.semantic_anchors)
            
            if N > 1:
                history_nodes[1:] = label_embs[:-1]
            history_nodes[0] = self.semantic_anchors[self.neutral_idx]

            all_nodes = torch.cat([text_nodes, audio_nodes, video_nodes, history_nodes], dim=0)
            batch_all_nodes.append(all_nodes)
            
            indices_row = []
            indices_col = []
            values = []
            for j in range(N):
                rows = [j, N+j, 2*N+j, 3*N+j]
                col = j 
                indices_row.extend(rows)
                indices_col.extend([col] * 4)
                values.extend([1.0] * 4)
            i_idx = torch.LongTensor([indices_row, indices_col]).to(self.cfg.device)
            v_val = torch.FloatTensor(values).to(self.cfg.device)
            H_inj = torch.sparse_coo_tensor(i_idx, v_val, size=(4*N, N), device=self.cfg.device)
            batch_H_inj.append(H_inj)

        return batch_all_nodes, batch_H_inj, encoder_outputs, batch_text_masks, labels_ids, all_class_labels, sr_nos, sentiment_token_indexs, emotion_token_indexs, batch_input_ids

    def train(self):
        num_training_steps_per_epoch = self.reader.train_steps
        switch_point_idx = self.cfg.epochs // 2
        start_epoch = 1
        optimizer = None
        scheduler = None
        loaded_state = None

        if self.cfg.ckpt:
            state_path = os.path.join(self.cfg.ckpt, "training_state.bin")
            if os.path.exists(state_path):
                self.logger.info(f"Found training state at {state_path}, resuming training...")
                loaded_state = torch.load(state_path, map_location=self.cfg.device)
                start_epoch = loaded_state['epoch'] + 1
            else:
                self.logger.info(f"No training_state.bin found, starting from weights only.")

        if (start_epoch - 1) > switch_point_idx:
             optimizer, scheduler = self.get_optimizer_and_scheduler(
                num_training_steps_per_epoch, self.cfg.learning_rate, 10, self.cfg.warmup_ratio, False)
        elif (start_epoch - 1) == switch_point_idx:
             optimizer, scheduler = self.get_optimizer_and_scheduler(
                num_training_steps_per_epoch, self.cfg.learning_rate, 10, self.cfg.warmup_ratio, False)
        else:
            is_freeze_stage_1 = True
            if self.cfg.dataset in ['mustard', 'memotion', 'mosei']:
                is_freeze_stage_1 = True if (self.cfg.use_audio_mode or self.cfg.use_video_mode) else False
            optimizer, scheduler = self.get_optimizer_and_scheduler(
                        num_training_steps_per_epoch, self.cfg.s_learning_rate, self.cfg.epochs - 10, self.cfg.warmup_ratio, is_freeze_stage_1)
        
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

        for epoch in (range(start_epoch, self.cfg.epochs + 1)):
            if (epoch - 1) == switch_point_idx:
                self.logger.info("Switching to Stage 2 training...")
                torch.cuda.empty_cache()
                optimizer, scheduler = self.get_optimizer_and_scheduler(
                    num_training_steps_per_epoch, self.cfg.learning_rate, 10, self.cfg.warmup_ratio, False)

            self.model.train()
            self.model.zero_grad()
            step = 0

            for batch in self.reader.get_data_iterator(self.reader.data['train'], shuffle=True, batch_size=self.cfg.batch_size):
                start_time = time.time()
                
                batch_all_nodes, batch_H_inj, batch_text_features, batch_text_masks, labels_ids, all_class_labels, _, _, _, _ = self.process_batch(batch, phase='train')

                updated_text_features_list = []
                for i in range(len(batch_all_nodes)):
                    nodes = batch_all_nodes[i]
                    H = batch_H_inj[i]
                    out_nodes = self.model.hgnn((nodes, H))
                    N = H.shape[1] 
                    text_part = out_nodes[:N, :]
                    updated_text_features_list.append(text_part)

                batch_multi_features, batch_multi_masks, _ = self.pad_features(updated_text_features_list, 'text')
                labels_ids = torch.stack(self.pad_batch_sequences(labels_ids)).to(self.cfg.device)

                outputs = self.model(encoder_outputs=batch_text_features,
                                        attention_mask=batch_text_masks,
                                        audio_hidden_states=batch_multi_features,
                                        audio_attention_mask=batch_multi_masks,
                                        labels=labels_ids,
                                        return_dict=True)
                
                if self.cfg.use_weighted_loss and self.class_weights is not None:
                    logits = outputs.logits
                    sample_labels_idx = []
                    for l in all_class_labels:
                         sample_labels_idx.append(self.label2idx.get(l, self.neutral_idx))
                    sample_labels = torch.tensor(sample_labels_idx).to(self.cfg.device) 
                    batch_weights = self.class_weights[sample_labels] 
                    loss_fct = nn.CrossEntropyLoss(ignore_index=-100, reduction='none')
                    loss_per_token = loss_fct(logits.permute(0, 2, 1), labels_ids) 
                    mask = (labels_ids != -100).float()
                    loss_per_sample = (loss_per_token * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6) 
                    weighted_loss = (loss_per_sample * batch_weights).mean()
                    loss = weighted_loss
                else:
                    loss = outputs.loss
                
                pred = torch.argmax(outputs[1], dim=-1)
                num_resp_correct, num_resp_count = self.count_tokens(pred, labels_ids, pad_id=self.reader.pad_token_id)
                step_outputs = {"loss": loss.item(), "correct": num_resp_correct.item(), "count": num_resp_count.item()}

                if self.cfg.grad_accum_steps > 1:
                    loss = loss / self.cfg.grad_accum_steps

                loss.backward()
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

        for batch in self.reader.get_data_iterator(self.reader.data['dev'], batch_size=self.cfg.batch_size):
            start_time = time.time()
            with torch.no_grad():
                batch_all_nodes, batch_H_inj, batch_text_features, batch_text_masks, labels_ids, _, _, _, _, _ = self.process_batch(batch, phase='test')
                updated_text_features_list = []
                for i in range(len(batch_all_nodes)):
                    out_nodes = self.model.hgnn((batch_all_nodes[i], batch_H_inj[i]))
                    N = batch_H_inj[i].shape[1]
                    updated_text_features_list.append(out_nodes[:N, :])
                batch_multi_features, batch_multi_masks, _ = self.pad_features(updated_text_features_list, 'text')
                labels_ids = torch.stack(self.pad_batch_sequences(labels_ids)).to(self.cfg.device)
                outputs = self.model(encoder_outputs=batch_text_features,
                                        attention_mask=batch_text_masks,
                                        audio_hidden_states=batch_multi_features,
                                        audio_attention_mask=batch_multi_masks,
                                        labels=labels_ids,
                                        return_dict=True)
                loss = outputs[0]
                pred = torch.argmax(outputs[1], dim=-1)
                num_resp_correct, num_resp_count = self.count_tokens(pred, labels_ids, pad_id=self.reader.pad_token_id)
                all_loss += loss.item()
                step_outputs = {"loss": loss.item(), "correct": num_resp_correct.item(), "count": num_resp_count.item()}
                reporter.step(start_time, lr=None, step_outputs=step_outputs, is_train=False)
        reporter.info_stats("dev")
        return all_loss

    def predict(self):
        self.model.eval()
        early_stopping = True if self.cfg.beam_size > 1 else False
        predict_res = {}

        # 映射字典，处理 reader 传来的标签不一致问题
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

        for batch in self.reader.get_data_iterator(self.reader.data['test'], batch_size=self.cfg.test_batch_size):
             with torch.no_grad():
                batch_all_nodes, batch_H_inj, batch_text_features, batch_text_masks, labels_ids, _, sr_nos, sentiment_idx, emotion_idx, input_ids_log = self.process_batch(batch, phase='test')
                
                updated_text_features_list = []
                for i in range(len(batch_all_nodes)):
                    out_nodes = self.model.hgnn((batch_all_nodes[i], batch_H_inj[i]))
                    N = batch_H_inj[i].shape[1]
                    updated_text_features_list.append(out_nodes[:N, :])

                batch_multi_features, batch_multi_masks, _ = self.pad_features(updated_text_features_list, 'text')
                labels_ids_tensor = torch.stack(self.pad_batch_sequences(labels_ids)).to(self.cfg.device)

                outputs = self.model.generate(encoder_outputs=batch_text_features,
                                    attention_mask=batch_text_masks,
                                    audio_hidden_states=batch_multi_features,
                                    audio_attention_mask=batch_multi_masks,
                                    max_length=200,
                                    do_sample=self.cfg.do_sample,
                                    num_beams=self.cfg.beam_size,
                                    early_stopping=early_stopping,
                                    temperature=self.cfg.temperature,
                                    return_dict_in_generate=True)
                
                gen_seqs = outputs.sequences.cpu().numpy().tolist()

                for i in range(len(batch[0])):
                    curr_out = gen_seqs[i][1:] 
                    if self.reader.eos_token_id in curr_out:
                        curr_out = curr_out[:curr_out.index(self.reader.eos_token_id)]
                    
                    predict_res[sr_nos[i]] = {
                        'input_ids': self.reader.tokenizer.decode(input_ids_log[i]),
                        'resp': self.reader.tokenizer.decode(labels_ids[i]),
                        'resp_gen': self.reader.tokenizer.decode(curr_out)
                    }

                    # --- 修复点 2: 健壮的文本解析 (Whitelist Matching) ---
                    emotion_pred = 'neutral' 
                    sentiment_pred = 'neutral'
                    
                    gen_text = predict_res[sr_nos[i]]['resp_gen']
                    
                    # 1. 解析情感 (在 emotion_labels 中搜索)
                    found_emos = []
                    for label in self.emotion_labels:
                        if label in gen_text:
                            found_emos.append(label)
                    
                    if found_emos:
                        # 启发式：取最长的匹配（防止 substring 误判，虽不常见），或者取第一次出现的
                        # 这里简单取第一个匹配到的
                        emotion_pred = found_emos[0]
                    else:
                        # 尝试处理 'frustrated' -> 'frustration' 这种 model 生成了变体的情况
                        if 'frustrated' in gen_text and 'frustration' in self.emotion_labels:
                            emotion_pred = 'frustration'
                        elif 'excited' in gen_text and 'excitement' in self.emotion_labels:
                            emotion_pred = 'excitement'

                    # 2. 解析情感极性
                    for label in self.sentiment_labels:
                        if label in gen_text:
                            sentiment_pred = label
                            break

                    predict_res[sr_nos[i]]['emotion_pred'] = emotion_pred
                    predict_res[sr_nos[i]]['sentiment_pred'] = sentiment_pred
                    
                    # --- 修复点 3: 获取并写入真实标签 (Ground Truth) ---
                    # 从 labels_ids 中解码
                    emotion_label_gt = self.reader.tokenizer.decode([labels_ids[i][emotion_idx[i]]])
                    sentiment_label_gt = self.reader.tokenizer.decode([labels_ids[i][sentiment_idx[i]]])
                    
                    # 处理 GT 标签可能的格式不一致 (如 'frustrated' vs 'frustration')
                    if emotion_label_gt in map_fix: emotion_label_gt = map_fix[emotion_label_gt]
                    
                    predict_res[sr_nos[i]]['emotion_label'] = emotion_label_gt
                    predict_res[sr_nos[i]]['sentiment_label'] = sentiment_label_gt
                    # -------------------------------------------------------------

        if self.cfg.output:
            save_json(predict_res, os.path.join(self.cfg.ckpt, self.cfg.output))
        try:
            scores = evaluate_metrics(os.path.join(self.cfg.ckpt, self.cfg.output), self.cfg.dataset, self.logger)
            self.logger.info(scores)
        except Exception as e:
            self.logger.error(f"Evaluation error: {e}")