from transformers import T5Tokenizer
import os
from io_utils import *
import torch
import numpy as np
import random


class Reader():
    def __init__(self, model_path, data_dir, logger, window_size, batch_size, has_dev=True, audio_encoder='hubert_base') -> None:
        self.logger = logger
        self.tokenizer = self.init_tokenizer(model_path)
        self.data_dir = data_dir
        self.window_size = window_size
        self.batch_size = batch_size
        encoded_data_path = os.path.join(self.data_dir, "encoded_data.pkl")
        self.audio_feature_path = os.path.join(self.data_dir, "audio_features_{}.pkl".format(audio_encoder))
        self.video_feature_path = os.path.join(self.data_dir, "video_features.pkl")
        self.audio_encoder = audio_encoder

        if os.path.exists(encoded_data_path):
            self.logger.info("Load encoded data from {}".format(encoded_data_path))
            self.data = load_pickle(encoded_data_path)
            
            # === 修复点 1: 安全检查新字段 (修复 KeyError: 0) ===
            needs_patch = False
            if 'train' in self.data and len(self.data['train']) > 0:
                # 获取字典中的第一个 Key (通常是对话长度，不一定是 0)
                first_key = next(iter(self.data['train']))
                if len(self.data['train'][first_key]) > 0:
                    # 获取第一个对话的第一个 utterance
                    first_utt = self.data['train'][first_key][0][0]
                    if 'label_self_history' not in first_utt:
                        needs_patch = True
            
            if needs_patch:
                self.logger.info("New architecture fields missing. Patching data in-memory (List format)...")
                self._patch_missing_fields()
        else:
            self._re_encode(encoded_data_path, has_dev)
        
        self.train_steps = self.get_num_training_steps_per_epoch('train')

    def _patch_missing_fields(self):
        """
        原地修补数据 (Ultimate Version)：
        补全 label_self_history, label_global_history 以及 speaker_history。
        确保它们都是与 window_size 对应的 LIST。
        """
        self.logger.info("Patching data: Generating label histories AND speaker histories...")
        for data_type in self.data: # train, dev, test
            for length_key in self.data[data_type]:
                dialogues = self.data[data_type][length_key]
                for dial in dialogues: 
                    # dial 是一个列表，包含该对话的所有 utterences (按顺序)
                    
                    # 1. 提取全对话的 Speaker 和 Label 序列，用于回溯
                    all_speakers = [utt['speaker'] for utt in dial]
                    all_labels = [utt['emotion_label'] for utt in dial]
                    
                    # 2. 预计算每个时间步 t 的 Self History (上一句自己)
                    self_hist_map = []
                    last_seen_emotion = {} # speaker -> emotion
                    for t, (spk, lab) in enumerate(zip(all_speakers, all_labels)):
                        prev_emo = last_seen_emotion.get(spk, 'neutral')
                        self_hist_map.append(prev_emo)
                        last_seen_emotion[spk] = lab 
                        
                    # 3. 预计算每个时间步 t 的 Global History (上一句任何人)
                    global_hist_map = []
                    prev_global = 'neutral'
                    for lab in all_labels:
                        global_hist_map.append(prev_global)
                        prev_global = lab

                    # 4. 将结果注入到每个 utt 的窗口中
                    for t, utt in enumerate(dial):
                        # utt['history'] 是文本窗口，例如 [u_t-2, u_t-1, u_t]
                        # 这是一个非常可靠的长度参考
                        window_len = len(utt['history'])
                        
                        # 计算窗口起始索引
                        # 窗口结束于 t，长度为 window_len
                        # 比如 t=2, len=3 (0,1,2), start=0
                        start_idx = t - window_len + 1
                        
                        utt_self_history_list = []
                        utt_global_history_list = []
                        utt_speaker_history_list = [] # <--- 新增容器
                        
                        for i in range(start_idx, t + 1):
                            if i < 0: 
                                # 填充 padding 情况 (虽然通常 history 已经处理好了)
                                utt_self_history_list.append('neutral')
                                utt_global_history_list.append('neutral')
                                # 如果 i < 0，说明 text history 里可能有 padding token 对应的位置
                                # 但通常 reader 逻辑是直接截断的。
                                # 这里为了安全，如果越界就填当前 speaker 或者 'unknown'
                                # 但实际上根据 logic，i 应该对应 history[idx]
                                if len(utt_speaker_history_list) < len(utt['history']):
                                     utt_speaker_history_list.append(utt['speaker']) 
                            else:
                                utt_self_history_list.append(self_hist_map[i])
                                utt_global_history_list.append(global_hist_map[i])
                                utt_speaker_history_list.append(all_speakers[i]) # <--- 补全 Speaker
                        
                        # 赋值
                        utt['label_self_history'] = utt_self_history_list
                        utt['label_global_history'] = utt_global_history_list
                        utt['speaker_history'] = utt_speaker_history_list # <--- 关键修复：赋值回去
        
        self.logger.info("Data patched successfully: History fields (Label & Speaker) are now Lists aligned with window size.")

    def _re_encode(self, encoded_data_path, has_dev):
        self.logger.info("Encode data and save to {}".format(encoded_data_path))
        train = self.encode_data("train")
        test = self.encode_data("test")
        if has_dev:
            dev = self.encode_data("dev")
        else:
            dev = self.encode_data("test")

        self.data = {"train": train, "dev": dev, "test": test}
        save_pickle(self.data, encoded_data_path)

    def get_num_training_steps_per_epoch(self, data_type):
        # 1. 扁平化：先把所有对话拿出来 (模拟新 Iterator 的逻辑)
        all_dialogues = []
        if data_type in self.data:
            for turn_num in self.data[data_type]:
                all_dialogues.extend(self.data[data_type][turn_num])
        
        # 2. 排序：模拟 Iterator 的 Smart Batching 排序
        # 注意：这里只为了计算步数，不用 shuffle
        all_dialogues.sort(key=lambda x: len(x))
        
        # 3. 模拟分 Batch 并累加步数
        num_steps = 0
        # 生成 Batch 索引 [0, 64, 128, ...]
        batch_indices = list(range(0, len(all_dialogues), self.batch_size))
        
        for idx in batch_indices:
            # 取出一个虚拟 Batch
            batch_dias = all_dialogues[idx : idx + self.batch_size]
            if len(batch_dias) > 0:
                # 这个 Batch 需要跑的步数 = Batch 中最长对话的轮数
                max_len = max([len(d) for d in batch_dias])
                num_steps += max_len
            
        return num_steps

    def init_tokenizer(self, model_path):
        tokenizer = T5Tokenizer.from_pretrained('./pretrained_model/')

        special_tokens = []

        special_tokens.append('<bos_emotion>')
        special_tokens.append('<eos_emotion>')
        special_tokens.append('<bos_sentiment>')
        special_tokens.append('<eos_sentiment>')
        special_tokens.append('<bos_audio>')
        special_tokens.append('<eos_audio>')
        special_tokens.append('<bos_video>')
        special_tokens.append('<eos_video>')
        special_tokens.append('<eos_status>')
        special_tokens.append('<bos_resp>')

        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

        return tokenizer
    
    @property
    def bos_audio(self):
        return "<bos_audio>"

    @property
    def eos_audio(self):
        return "<eos_audio>"

    @property
    def bos_video(self):
        return "<bos_video>"

    @property
    def eos_video(self):
        return "<eos_video>"

    @property
    def bos_emotion(self):
        return "<bos_emotion>"

    @property
    def eos_emotion(self):
        return "<eos_emotion>"
    
    @property
    def bos_resp(self):
        return "<bos_resp>"

    @property
    def eos_sentiment(self):
        return "<eos_sentiment>"

    @property
    def bos_sentiment(self):
        return "<bos_sentiment>"
    
    @property
    def eos_status(self):
        return "<eos_status>"

    @property
    def pad_token(self):
        return self.tokenizer.pad_token

    @property
    def pad_token_id(self):
        return self.tokenizer.pad_token_id

    @property
    def eos_token(self):
        return self.tokenizer.eos_token

    @property
    def eos_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def bos_token(self):
        return self.tokenizer.bos_token

    @property
    def bos_token_id(self):
        return self.tokenizer.bos_token_id

    @property
    def unk_token(self):
        return self.tokenizer.unk_token

    @property
    def max_seq_len(self):
        return self.tokenizer.model_max_length

    @property
    def vocab_size(self):
        return len(self.tokenizer)

    def get_token_id(self, token):
        return self.tokenizer.convert_tokens_to_ids(token)
    
    def encode_text(self, text, bos_token=None, eos_token=None):
        tokens = text.split() if isinstance(text, str) else text

        assert isinstance(tokens, list)

        if bos_token is not None:
            if isinstance(bos_token, str):
                bos_token = [bos_token]

            tokens = bos_token + tokens

        if eos_token is not None:
            if isinstance(eos_token, str):
                eos_token = [eos_token]

            tokens = tokens + eos_token

        encoded_text = self.tokenizer.encode(" ".join(tokens))

        return encoded_text

    def collate_fn(self, batch, max_length):
        max_len = 0
        for seq in batch:
            max_len = max(max_len, len(seq))
        def pad_sequence(seq, max_len):
            if len(seq) > max_length:
                return torch.tensor([3] + list(seq)[-max_length + 1:])
            return torch.tensor(list(seq) + [self.pad_token_id]*(min(max_len, max_length) - len(seq)))

        padded_sequences = [pad_sequence(seq, max_len) for seq in batch]
        return torch.stack(padded_sequences)

    def random_dic(self, dicts):
        dict_key_ls = list(dicts.keys())
        random.shuffle(dict_key_ls)
        new_dic = {}
        for key in dict_key_ls:
            new_dic[key] = dicts.get(key)
        return new_dic

    # MELD Reader 使用基类的这个 iterator
    def get_data_iterator(self, data, shuffle=False, dia_order=True, batch_size=1):
        if not dia_order:
            # === 非时序模式 (保持原样逻辑，但优化为全局打乱) ===
            data_set = []
            for turn_num in data:
                dias = data[turn_num]
                for turns in dias:
                    for turn in turns:
                        data_set.append(turn)
            
            if shuffle:
                random.shuffle(data_set)
            
            i = 0
            while i < len(data_set):
                batch_dias = data_set[i : i + batch_size]
                batch = []
                for b_i in range(len(batch_dias)):
                    # 复用之前的字段提取逻辑
                    inputs = {}
                    inputs['label_ids'] = batch_dias[b_i]['resp']
                    inputs['class_label'] = batch_dias[b_i]['emotion_label']
                    inputs['label_history'] = batch_dias[b_i]['label_history']
                    inputs['label_self_history'] = batch_dias[b_i]['label_self_history']
                    inputs['label_global_history'] = batch_dias[b_i]['label_global_history']
                    inputs['sr_no'] = batch_dias[b_i]['sr_no']
                    inputs['emotion_token_index'] = batch_dias[b_i]['emotion_token_index']
                    inputs['sentiment_token_index'] = batch_dias[b_i]['sentiment_token_index']
                    inputs['dia_emotion_forecast'] = batch_dias[b_i]['dia_emotion_forecast']
                    inputs['user_emotion_forecast'] = batch_dias[b_i]['user_emotion_forecast']
                    inputs['speaker'] = batch_dias[b_i]['speaker']
                    inputs['speaker_history'] = batch_dias[b_i]['speaker_history']
                    inputs['video_history'] = batch_dias[b_i]['video_history']
                    inputs['audio_history'] = batch_dias[b_i]['audio_history']
                    inputs['text_history'] = batch_dias[b_i]['history']
                    inputs['g'] = batch_dias[b_i]['g']
                    batch.append(inputs)

                yield batch, False
                i += batch_size

        else:
            # === 时序模式 (核心修改部分) ===
            # 1. 扁平化：收集所有对话，不再按 key 隔离
            all_dialogues = []
            for turn_num in data:
                all_dialogues.extend(data[turn_num])
            
            # 2. 排序：按对话长度排序 (Smart Batching)
            # 这样可以保证一个 batch 内的样本长度尽可能一致，减少计算浪费
            # 如果 shuffle=True，我们在生成 batch 块之后打乱 batch 的顺序，而不是样本顺序
            if shuffle:
                # 为了增强随机性，我们可以在排序前先做一次局部扰动，或者完全随机
                # 但为了解决你的“名存实亡”问题，长度相近的在一起是最高效的
                # 这里采用：先按长度排序，切分 batch，然后 shuffle batch 的顺序
                all_dialogues.sort(key=lambda x: len(x))
            
            # 3. 生成 Batch 索引列表
            # num_batches = (len(all_dialogues) + batch_size - 1) // batch_size
            batch_indices = list(range(0, len(all_dialogues), batch_size))
            
            if shuffle:
                random.shuffle(batch_indices) # 打乱 Batch 的执行顺序
            
            # 4. 遍历每个 Batch
            for idx in batch_indices:
                # 取出一个 Batch 的原始对话列表 (长度可能参差不齐，但因为排过序，差异不大)
                batch_dias_raw = all_dialogues[idx : idx + batch_size]
                
                # 获取当前 Batch 中最长的对话长度
                max_turn_len = max([len(d) for d in batch_dias_raw])
                
                is_start = True
                
                # 5. 逐轮次 (Turn) 遍历
                for t_i in range(max_turn_len):
                    batch = []
                    
                    # 遍历 Batch 中的每个样本
                    for b_i in range(len(batch_dias_raw)):
                        current_dialogue = batch_dias_raw[b_i]
                        
                        # 【关键判断】：如果当前样本还有第 t_i 轮，则加入；否则跳过 (Masking by omission)
                        if t_i < len(current_dialogue):
                            turn_data = current_dialogue[t_i]
                            
                            inputs = {}
                            inputs['label_ids'] = turn_data['resp']
                            inputs['class_label'] = turn_data['emotion_label']
                            inputs['label_history'] = turn_data['label_history']
                            inputs['label_self_history'] = turn_data['label_self_history']
                            inputs['label_global_history'] = turn_data['label_global_history']
                            inputs['sr_no'] = turn_data['sr_no']
                            inputs['emotion_token_index'] = turn_data['emotion_token_index']
                            inputs['sentiment_token_index'] = turn_data['sentiment_token_index']
                            inputs['dia_emotion_forecast'] = turn_data['dia_emotion_forecast']
                            inputs['user_emotion_forecast'] = turn_data['user_emotion_forecast']
                            inputs['speaker'] = turn_data['speaker']
                            inputs['speaker_history'] = turn_data['speaker_history']
                            inputs['audio_history'] = turn_data['audio_history']
                            inputs['video_history'] = turn_data['video_history']
                            inputs['text_history'] = turn_data['history']
                            inputs['g'] = turn_data['g']
                            batch.append(inputs)
                    
                    # 只有当 batch 非空时才 yield
                    # (随着 t_i 增加，batch list 的长度会逐渐变小，这是正常的动态 Batching)
                    if len(batch) > 0:
                        yield batch, is_start
                        is_start = False


class MELDReader(Reader):

    def __init__(self, model_path, data_dir, logger, window_size, batch_size, audio_encoder, has_dev=False) -> None:
        super().__init__(model_path, data_dir, logger, window_size, batch_size, has_dev, audio_encoder)

    def encode_data(self, data_type):
        data = load_json(os.path.join(self.data_dir, "{}_data.json".format(data_type)))
        audio_features = load_pickle(self.audio_feature_path)[data_type]
        video_features = load_pickle(self.video_feature_path)[data_type]
        encoded_data = {}

        for turn_num in data:
            if turn_num not in encoded_data:
                encoded_data[turn_num] = []
            for dialogue_ID in data[turn_num]:
                dialogues = data[turn_num][dialogue_ID]
                encoded_dial = []
                history = []
                label_history = [] 
                audio_history = []
                video_history = []
                user_rec = []
                emotion_forecast_history = []
                user_history_ids = {}
                
                # === 追踪变量 ===
                speaker_last_emotion = {} # {speaker_name: last_emotion_label}
                global_prev_emotion = 'neutral' # 默认初始为 neutral
                # ===============

                for Utterance_ID in dialogues:
                    enc = {}
                    utt = dialogues[Utterance_ID]
                    curr_speaker = utt['speaker']

                    if curr_speaker not in user_history_ids:
                        user_history_ids[curr_speaker] = []
                    
                    enc["sr_no"] = utt["sr_no"]
                    enc["user"] = self.encode_text(utt["utterance"], self.bos_token, self.eos_token)
                    enc["history"] = []
                    enc["label_history"] = []
                    enc["audio_history"] = []
                    enc["video_history"] = []
                    pre_users = []
                    enc["dia_emotion_forecast"] = []
                    enc["user_emotion_forecast"] = [self.tokenizer.encode('none')[0]]

                    # === 提取 Self History 和 Global History ===
                    # 1. Self History: 如果该说话人之前说过话，取上次情感；否则 'neutral'
                    self_prev_label = speaker_last_emotion.get(curr_speaker, 'neutral')
                    enc["label_self_history"] = self_prev_label

                    # 2. Global History: 取上一句的情感；如果是第一句，为 'neutral'
                    enc["label_global_history"] = global_prev_emotion
                    # ============================================

                    if self.window_size > 0:
                        start = -self.window_size
                        for u in history[start:]:
                            enc["history"].append(u)
                        for l in label_history[start:]: 
                            enc["label_history"].append(l)
                        for a in audio_history[start:]:
                            enc["audio_history"].append(a)
                        for v in video_history[start:]:
                            enc["video_history"].append(v)
                        for u in user_rec[start:]:
                            pre_users.append(u)
                        for e in emotion_forecast_history[start:]:
                            enc["dia_emotion_forecast"].append(e)
                    
                    enc["user_emotion_forecast"].append(self.tokenizer.encode(self.eos_status)[0])
                    enc["user_emotion_forecast"].append(self.tokenizer.encode(self.bos_resp)[0])
                    enc['resp'] = self.encode_text(utt["sentiment_label"], self.bos_token, self.eos_token)
                    enc['emotion_label'] = utt['emotion_label']
                    
                    # --- 更新状态 ---
                    speaker_last_emotion[curr_speaker] = enc['emotion_label']
                    global_prev_emotion = enc['emotion_label']
                    # ---------------

                    enc["history"].append(enc['user'])
                    enc["label_history"].append(enc['emotion_label']) 

                    bos_emotion_index = enc['resp'].index(self.tokenizer.encode(self.bos_emotion)[0])
                    bos_sentiment_index = enc['resp'].index(self.tokenizer.encode(self.bos_sentiment)[0])

                    enc['emotion_token_index'] = bos_emotion_index + 1
                    enc['sentiment_token_index'] = bos_sentiment_index + 1
                    
                    emotion = self.encode_text(utt['speaker'] + ": " + utt['emotion'] + ' & ' + utt['sentiment'], self.bos_token, self.eos_token)
                    enc["dia_emotion_forecast"].append(emotion)

                    feature_key = utt["feature_key"]
                    fix = ('_' + self.audio_encoder) if 'hubert' in self.audio_encoder else ''
                    if feature_key + fix in audio_features:
                        enc['audio_feature'] = audio_features[feature_key + fix]
                    if feature_key in video_features:
                        enc['video_feature'] = video_features[feature_key]
                    enc['audio_history'].append(enc['audio_feature'])
                    enc['video_history'].append(enc['video_feature'])
                    enc['speaker'] = utt['speaker']
                    pre_users.append(utt['speaker'])
                    enc['speaker_history'] = pre_users[:] # 保存完整的历史说话人列表

                    node_num = len(enc['audio_history'])
                    g = [[0] * node_num for i in range(node_num)]
                    for i in range(node_num):
                        if i > 0:
                            g[i][i - 1] = 1 + np.exp(-1)
                        for j in range(i):
                            if pre_users[j] == pre_users[i]:
                                g[i][j] = 1 + np.exp(j - i)
                    enc['g'] = g

                    history.append(enc["user"][:-1] + enc['resp'][11:])
                    label_history.append(enc['emotion_label']) 
                    emotion_forecast_history.append(emotion)
                    user_history_ids[utt['speaker']].append(len(history) - 1)
                    audio_history.append(enc['audio_feature'])
                    video_history.append(enc['video_feature'])
                    encoded_dial.append(enc)
                    user_rec.append(utt['speaker'])
                encoded_data[turn_num].append(encoded_dial)
        
        return encoded_data

class IEMOCAPReader(Reader):

    def __init__(self, model_path, data_dir, logger, window_size, batch_size, audio_encoder, has_dev=False) -> None:
        super().__init__(model_path, data_dir, logger, window_size, batch_size, has_dev, audio_encoder)

    def encode_data(self, data_type):
        data = load_json(os.path.join(self.data_dir, "{}_data.json".format(data_type)))
        audio_features = load_pickle(self.audio_feature_path)[data_type]
        video_features = load_pickle(self.video_feature_path)[data_type]
        encoded_data = {}

        for turn_num in data:
            if turn_num not in encoded_data:
                encoded_data[turn_num] = []
            for dialogue_ID in data[turn_num]:
                dialogues = data[turn_num][dialogue_ID]
                encoded_dial = []
                history = []
                label_history = [] 
                audio_history = []
                video_history = []
                user_rec = []
                emotion_forecast_history = []
                user_history_ids = {}

                # === 追踪变量 ===
                speaker_last_emotion = {} # {speaker_name: last_emotion_label}
                global_prev_emotion = 'neutral' 
                # ===============

                for Utterance_ID in dialogues:
                    enc = {}
                    utt = dialogues[Utterance_ID]
                    curr_speaker = utt['speaker']

                    if curr_speaker not in user_history_ids:
                        user_history_ids[curr_speaker] = []
                    
                    enc["sr_no"] = utt["sr_no"]
                    enc["user"] = self.encode_text(utt["utterance"], self.bos_token, self.eos_token)
                    enc["history"] = []
                    enc["label_history"] = []
                    enc["audio_history"] = []
                    enc["video_history"] = []
                    enc["dia_emotion_forecast"] = []
                    pre_users = []
                    enc["user_emotion_forecast"] = [self.tokenizer.encode('none')[0]]

                    # === 提取 Self History 和 Global History ===
                    # 1. Self History
                    self_prev_label = speaker_last_emotion.get(curr_speaker, 'neutral')
                    enc["label_self_history"] = self_prev_label

                    # 2. Global History
                    enc["label_global_history"] = global_prev_emotion
                    # ============================================

                    if self.window_size > 0:
                        start = -self.window_size
                        for u in history[start:]:
                            enc["history"].append(u)
                        for l in label_history[start:]: 
                            enc["label_history"].append(l)
                        for a in audio_history[start:]:
                            enc["audio_history"].append(a)
                        for v in video_history[start:]:
                            enc["video_history"].append(v)
                        for u in user_rec[start:]:
                            pre_users.append(u)
                        for e in emotion_forecast_history[start:]:
                            enc["dia_emotion_forecast"].append(e)
                    enc["user_emotion_forecast"].append(self.tokenizer.encode(self.eos_status)[0])
                    enc["user_emotion_forecast"].append(self.tokenizer.encode(self.bos_resp)[0])
                    enc['resp'] = self.encode_text(utt["sentiment_label"], self.bos_token, self.eos_token)
                    enc['emotion_label'] = utt['emotion_label']
                    
                    # --- 更新状态 ---
                    speaker_last_emotion[curr_speaker] = enc['emotion_label']
                    global_prev_emotion = enc['emotion_label']
                    # ---------------

                    enc["history"].append(enc['user'])
                    enc["label_history"].append(enc['emotion_label']) 

                    bos_emotion_index = enc['resp'].index(self.tokenizer.encode(self.bos_emotion)[0])
                    bos_sentiment_index = enc['resp'].index(self.tokenizer.encode(self.bos_sentiment)[0])

                    enc['emotion_token_index'] = bos_emotion_index + 1
                    enc['sentiment_token_index'] = bos_sentiment_index + 1
                    enc["dia_emotion_forecast"].append(self.encode_text(utt['speaker'] + ": undetermined & undetermined", self.bos_token, self.eos_token))

                    emotion = self.encode_text(utt['speaker'] + ": " + utt['emotion'] + ' & ' + utt['sentiment'], self.bos_token, self.eos_token)

                    feature_key = utt["feature_key"]
                    fix = ('_' + self.audio_encoder) if 'hubert' in self.audio_encoder else ''
                    enc['audio_feature'] = audio_features[feature_key + fix]
                    enc['video_feature'] = video_features[feature_key]
                    enc['audio_history'].append(enc['audio_feature'])
                    enc['video_history'].append(enc['video_feature'])
                    enc['speaker'] = utt['speaker']
                    pre_users.append(utt['speaker'])
                    enc['speaker_history'] = pre_users[:] # 保存完整的历史说话人列表

                    node_num = len(enc['audio_history'])
                    g = [[0] * node_num for i in range(node_num)]
                    for i in range(node_num):
                        if i > 0:
                            g[i][i - 1] = 1 + np.exp(-1)
                        for j in range(i):
                            if pre_users[j] == pre_users[i]:
                                g[i][j] = 1 + np.exp(j - i)
                    enc['g'] = g

                    history.append(enc["user"][:-1] + enc['resp'][11:])
                    label_history.append(enc['emotion_label']) 
                    emotion_forecast_history.append(emotion)
                    user_history_ids[utt['speaker']].append(len(history) - 1)
                    audio_history.append(enc['audio_feature'])
                    video_history.append(enc['video_feature'])
                    encoded_dial.append(enc)
                    user_rec.append(utt['speaker'])
                encoded_data[turn_num].append(encoded_dial)
        
        return encoded_data

    # IEMOCAP Reader 需要单独修改它自己的 get_data_iterator
    def get_data_iterator(self, data, shuffle=False, dia_order=True, batch_size=1):
        if not dia_order:
            # === 非时序模式 (保持原样逻辑，但优化为全局打乱) ===
            data_set = []
            for turn_num in data:
                dias = data[turn_num]
                for turns in dias:
                    for turn in turns:
                        data_set.append(turn)
            
            if shuffle:
                random.shuffle(data_set)
            
            i = 0
            while i < len(data_set):
                batch_dias = data_set[i : i + batch_size]
                batch = []
                for b_i in range(len(batch_dias)):
                    # 复用之前的字段提取逻辑
                    inputs = {}
                    inputs['label_ids'] = batch_dias[b_i]['resp']
                    inputs['class_label'] = batch_dias[b_i]['emotion_label']
                    inputs['label_history'] = batch_dias[b_i]['label_history']
                    inputs['label_self_history'] = batch_dias[b_i]['label_self_history']
                    inputs['label_global_history'] = batch_dias[b_i]['label_global_history']
                    inputs['sr_no'] = batch_dias[b_i]['sr_no']
                    inputs['emotion_token_index'] = batch_dias[b_i]['emotion_token_index']
                    inputs['sentiment_token_index'] = batch_dias[b_i]['sentiment_token_index']
                    inputs['dia_emotion_forecast'] = batch_dias[b_i]['dia_emotion_forecast']
                    inputs['user_emotion_forecast'] = batch_dias[b_i]['user_emotion_forecast']
                    inputs['speaker'] = batch_dias[b_i]['speaker']
                    inputs['speaker_history'] = batch_dias[b_i]['speaker_history']
                    inputs['video_history'] = batch_dias[b_i]['video_history']
                    inputs['audio_history'] = batch_dias[b_i]['audio_history']
                    inputs['text_history'] = batch_dias[b_i]['history']
                    inputs['g'] = batch_dias[b_i]['g']
                    batch.append(inputs)

                yield batch, False
                i += batch_size

        else:
            # === 时序模式 (核心修改部分) ===
            # 1. 扁平化：收集所有对话，不再按 key 隔离
            all_dialogues = []
            for turn_num in data:
                all_dialogues.extend(data[turn_num])
            
            # 2. 排序：按对话长度排序 (Smart Batching)
            # 这样可以保证一个 batch 内的样本长度尽可能一致，减少计算浪费
            # 如果 shuffle=True，我们在生成 batch 块之后打乱 batch 的顺序，而不是样本顺序
            if shuffle:
                # 为了增强随机性，我们可以在排序前先做一次局部扰动，或者完全随机
                # 但为了解决你的“名存实亡”问题，长度相近的在一起是最高效的
                # 这里采用：先按长度排序，切分 batch，然后 shuffle batch 的顺序
                all_dialogues.sort(key=lambda x: len(x))
            
            # 3. 生成 Batch 索引列表
            # num_batches = (len(all_dialogues) + batch_size - 1) // batch_size
            batch_indices = list(range(0, len(all_dialogues), batch_size))
            
            if shuffle:
                random.shuffle(batch_indices) # 打乱 Batch 的执行顺序
            
            # 4. 遍历每个 Batch
            for idx in batch_indices:
                # 取出一个 Batch 的原始对话列表 (长度可能参差不齐，但因为排过序，差异不大)
                batch_dias_raw = all_dialogues[idx : idx + batch_size]
                
                # 获取当前 Batch 中最长的对话长度
                max_turn_len = max([len(d) for d in batch_dias_raw])
                
                is_start = True
                
                # 5. 逐轮次 (Turn) 遍历
                for t_i in range(max_turn_len):
                    batch = []
                    
                    # 遍历 Batch 中的每个样本
                    for b_i in range(len(batch_dias_raw)):
                        current_dialogue = batch_dias_raw[b_i]
                        
                        # 【关键判断】：如果当前样本还有第 t_i 轮，则加入；否则跳过 (Masking by omission)
                        if t_i < len(current_dialogue):
                            turn_data = current_dialogue[t_i]
                            
                            inputs = {}
                            inputs['label_ids'] = turn_data['resp']
                            inputs['class_label'] = turn_data['emotion_label']
                            inputs['label_history'] = turn_data['label_history']
                            inputs['label_self_history'] = turn_data['label_self_history']
                            inputs['label_global_history'] = turn_data['label_global_history']
                            inputs['sr_no'] = turn_data['sr_no']
                            inputs['emotion_token_index'] = turn_data['emotion_token_index']
                            inputs['sentiment_token_index'] = turn_data['sentiment_token_index']
                            inputs['dia_emotion_forecast'] = turn_data['dia_emotion_forecast']
                            inputs['user_emotion_forecast'] = turn_data['user_emotion_forecast']
                            inputs['speaker'] = turn_data['speaker']
                            inputs['speaker_history'] = turn_data['speaker_history']
                            inputs['audio_history'] = turn_data['audio_history']
                            inputs['video_history'] = turn_data['video_history']
                            inputs['text_history'] = turn_data['history']
                            inputs['g'] = turn_data['g']
                            batch.append(inputs)
                    
                    # 只有当 batch 非空时才 yield
                    # (随着 t_i 增加，batch list 的长度会逐渐变小，这是正常的动态 Batching)
                    if len(batch) > 0:
                        yield batch, is_start
                        is_start = False