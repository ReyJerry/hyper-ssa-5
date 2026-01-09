import os
import re
import itertools
import glob
import difflib
import shutil

# ================= 配置区域 =================
DEFAULT_CONFIG = {
    'dataset': 'meld',
    'window_size': '2',
    'epochs': '20',
    'batch_size': '8',
    'gat': '3',
    'num_implicit_edges': '16',
    'focal_weight': '10.0',
    'proto_w': '0.1',
    'struct_w': '0.1',
    'num_heads1': '4',
    'num_heads2': '8',
    's_learning_rate': '5e-5',
    'learning_rate': '3e-5',
    'warmup_ratio': '0.2',
    'audio_encoder': 'opensmile',
    'con_w': '0.001',
    'mode': 't',
    'arg_label': 'se',
    'emotion_constract': '', 
    'semantic_constract': '',
    'use_relation': ''
}

VAR_MAPPING = {
    'lr': 'learning_rate',
    'slr': 's_learning_rate',
    'edges': 'num_implicit_edges',
    'fw': 'focal_weight',
    'pw': 'proto_w',
    'sw': 'struct_w',
    'bs': 'batch_size',
    'ws': 'window_size',
    'gat': 'gat'
}
# ===========================================

def normalize_float(val):
    try:
        f_val = float(val)
        return str(f_val)
    except:
        return str(val)

def normalize_int(val):
    try:
        f_val = float(val)
        return str(int(f_val))
    except:
        return str(val)

def get_folder_name(cfg):
    INT_KEYS = {
        'window_size', 'epochs', 'gat', 'num_implicit_edges', 
        'batch_size', 'num_heads1', 'num_heads2'
    }

    keys_in_order = [
        'dataset', 'window_size', 'epochs', 'gat', 'num_implicit_edges',
        'focal_weight', 'proto_w', 'struct_w', 'num_heads1', 'num_heads2',
        's_learning_rate', 'learning_rate', 'warmup_ratio', 'batch_size',
        'mode', 'arg_label', 'audio_encoder', 'con_w',
        'emotion_constract', 'semantic_constract', 'use_relation'
    ]
    
    norm_cfg = {}
    for k in keys_in_order:
        raw_val = cfg.get(k, '')
        if k in INT_KEYS:
            norm_cfg[k] = normalize_int(raw_val)
        else:
            try:
                float(raw_val)
                norm_cfg[k] = normalize_float(raw_val)
            except:
                norm_cfg[k] = str(raw_val)

    folder_name = "{}-ws{}-epoch{}-gat{}-imp{}-fw{}-pw{}-sw{}-h1{}-h2{}-slr{}-lr{}-wr{}-bs{}-{}-{}-{}-cW{}{}{}{}".format(
        norm_cfg['dataset'], norm_cfg['window_size'], norm_cfg['epochs'], norm_cfg['gat'],
        norm_cfg['num_implicit_edges'], norm_cfg['focal_weight'], norm_cfg['proto_w'],
        norm_cfg['struct_w'], norm_cfg['num_heads1'], norm_cfg['num_heads2'],
        norm_cfg['s_learning_rate'], norm_cfg['learning_rate'], norm_cfg['warmup_ratio'],
        norm_cfg['batch_size'], norm_cfg['mode'], norm_cfg['arg_label'],
        norm_cfg['audio_encoder'], norm_cfg['con_w'], norm_cfg['emotion_constract'],
        norm_cfg['semantic_constract'], norm_cfg['use_relation']
    )
    return folder_name

def normalize_val(val):
    return normalize_float(val)

class ScriptParser:
    def __init__(self, script_path):
        self.path = script_path
        self.content = ""
        self.base_dir = None
        self.loops = {} 
        self.command_template = ""
        self.static_args = DEFAULT_CONFIG.copy()
        self.valid = False
        self._parse()

    def _parse(self):
        with open(self.path, 'r', encoding='utf-8') as f:
            self.content = f.read()

        bd_match = re.search(r'BASE_DIR=["\']?([^"\']+)["\']?', self.content)
        if not bd_match: return
        self.base_dir = os.path.normpath(bd_match.group(1).strip()).replace('\\', '/')
        
        for_pattern = re.compile(r'for\s+(\w+)\s+in\s+([^;]+);')
        for var, values in for_pattern.findall(self.content):
            self.loops[var] = [v.strip() for v in values.strip().split()]

        cmd_match = re.search(r'(CUDA_VISIBLE_DEVICES=.*?python main.py.*?)(\n\s*if|;|\|\||$)', self.content, re.DOTALL)
        if cmd_match:
            self.command_template = cmd_match.group(1).strip()
        else:
            cmd_match_simple = re.search(r'(python main.py.*?)(\n\s*if|;|\|\||$)', self.content, re.DOTALL)
            if cmd_match_simple:
                self.command_template = cmd_match_simple.group(1).strip()

        arg_pattern = re.compile(r'-(\w+)\s+([^\s\\]+)')
        for k, v in arg_pattern.findall(self.content):
            if not v.startswith('$'):
                self.static_args[k] = normalize_val(v)

        active_flags = set()
        potential_flags = [
            'use_focal_loss', 'use_weighted_loss', 'emotion_first', 'structured_label',
            'use_gat', 'use_audio_mode', 'use_video_mode', 'no_emotion_constract',
            'no_semantic_constract', 'no_use_relation'
        ]
        for flag in potential_flags:
            if f"-{flag}" in self.content: active_flags.add(flag)
        
        mode = 't'
        if 'use_audio_mode' in active_flags: mode += 'a'
        if 'use_video_mode' in active_flags: mode += 'v'
        self.static_args['mode'] = mode
        
        if 'structured_label' in active_flags: self.static_args['arg_label'] = 'structured'
        elif 'emotion_first' in active_flags: self.static_args['arg_label'] = 'es'
        else: self.static_args['arg_label'] = 'se'

        self.static_args['emotion_constract'] = "-no_econt" if 'no_emotion_constract' in active_flags else ""
        self.static_args['semantic_constract'] = "-no_scont" if 'no_semantic_constract' in active_flags else ""
        self.static_args['use_relation'] = "-no_relation" if 'no_use_relation' in active_flags else ""
        
        if 'use_gat' not in active_flags and 'gat' not in self.loops:
             self.static_args['gat'] = 'NO'

        self.valid = True

    def generate_combinations(self):
        if not self.loops:
            return [{'params': {}, 'folder': get_folder_name(self.static_args)}]
        keys = list(self.loops.keys())
        values_lists = list(self.loops.values())
        combos = []
        for values in itertools.product(*values_lists):
            current_params = self.static_args.copy()
            loop_vars = {}
            for i, key in enumerate(keys):
                val = values[i]
                config_key = VAR_MAPPING.get(key, key)
                norm_val = normalize_val(val)
                current_params[config_key] = norm_val
                loop_vars[key] = val 
            fname = get_folder_name(current_params)
            combos.append({'folder': fname, 'loop_vars': loop_vars, 'config_params': current_params})
        return combos

def scan_log_for_best(log_path):
    if not os.path.exists(log_path): return None
    patterns = [
        re.compile(r'\[INFO\] runner;\s+Acc:\s+([\d.]+)\s+Weighted-F1:\s+([\d.]+)', re.IGNORECASE),
        re.compile(r'Acc:\s+([\d.]+).*?F1:\s+([\d.]+)', re.IGNORECASE)
    ]
    best_sum = -1.0
    result = None
    try:
        with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                for p in patterns:
                    m = p.search(line)
                    if m:
                        acc = float(m.group(1))
                        f1 = float(m.group(2))
                        if acc <= 1.0: acc *= 100
                        if f1 <= 1.0: f1 *= 100
                        curr_sum = acc + f1
                        if curr_sum > best_sum:
                            best_sum = curr_sum
                            result = {'acc': acc, 'f1': f1, 'sum': curr_sum}
    except Exception: pass
    return result

def create_template_rerun(script_parser, missing_combos, gpu_id):
    orig_name = os.path.basename(script_parser.path)
    rerun_filename = f"./scripts/rerun_{orig_name}"
    
    lines = [
        "#!/bin/bash",
        f"# Auto-generated rerun for {orig_name}",
        "source /home/jiaxihu/miniconda3/bin/activate hyper",
        "cd \"$(dirname \"$0\")/..\"",
        f"BASE_DIR=\"{script_parser.base_dir}\"",
        "mkdir -p $BASE_DIR",
        "echo \"Starting Rerun...\"",
        "echo \"=====================================\""
    ]
    
    template = script_parser.command_template
    if not template: return None

    for item in missing_combos:
        loop_vars = item['loop_vars']
        desc = ", ".join([f"{k}={v}" for k,v in loop_vars.items()])
        
        cmd = template
        for var, val in loop_vars.items():
            cmd = re.sub(fr'\${var}(?!\w)', val, cmd)
            cmd = re.sub(fr'\$\{{?{var}\}}?', val, cmd)
        
        # 强力修正：替换 -flag value
        for var, val in loop_vars.items():
            flag_name = VAR_MAPPING.get(var, var)
            pattern = fr'-{flag_name}\s+[^\s\\]+'
            replacement = f'-{flag_name} {val}'
            if re.search(pattern, cmd):
                cmd = re.sub(pattern, replacement, cmd)
            else:
                cmd += f" -{flag_name} {val}"

        cmd = cmd.rstrip(' \\t\\n')

        if "CUDA_VISIBLE_DEVICES" in cmd:
            cmd = re.sub(r'CUDA_VISIBLE_DEVICES=[\d,]+', f'CUDA_VISIBLE_DEVICES={gpu_id}', cmd)
        else:
            cmd = f"CUDA_VISIBLE_DEVICES={gpu_id} " + cmd
            
        lines.append(f"echo \"Running missing: {desc}\"")
        lines.append(cmd)
    
    lines.append("echo \"Done!\"")
    
    with open(rerun_filename, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    os.chmod(rerun_filename, 0o755)
    return rerun_filename

def cleanup_checkpoints(all_scanned_paths, best_results_map):
    print("\n" + " 🧹 磁盘空间清理 (CHECKPOINT CLEANUP) ".center(80, "="))
    
    protected_paths = set()
    for db, res in best_results_map.items():
        if res and 'full_path' in res:
            protected_paths.add(os.path.normpath(res['full_path']))
            print(f"🛡️  PROTECTED (Global Best {db.upper()}):")
            print(f"    -> {os.path.basename(res['full_path'])}")

    print("-" * 80)
    total_freed_count = 0
    total_folders_checked = 0

    for folder_path in all_scanned_paths:
        norm_path = os.path.normpath(folder_path)
        total_folders_checked += 1
        
        if norm_path in protected_paths:
            continue
        
        ckpt_dirs = glob.glob(os.path.join(norm_path, "ckpt-epoch*"))
        
        if ckpt_dirs:
            folder_name = os.path.basename(norm_path)
            display_name = folder_name[-40:] if len(folder_name) > 40 else folder_name
            
            if len(ckpt_dirs) > 1:
                print(f"⏳ Skipping ...{display_name}")
                print(f"   Reason: Found {len(ckpt_dirs)} ckpts (Likely Running/Incomplete).")
                continue

            print(f"🗑️  Cleaning {len(ckpt_dirs)} ckpts in ...{display_name}")
            for ckpt in ckpt_dirs:
                try:
                    shutil.rmtree(ckpt) 
                    total_freed_count += 1
                except Exception as e:
                    print(f"    ❌ Error deleting {os.path.basename(ckpt)}: {e}")

    if total_freed_count == 0:
        print("✨ No checkpoints needed cleaning (or already cleaned).")
    else:
        print(f"\n✨ Cleanup finished! Removed {total_freed_count} checkpoint folders.")
    print("=" * 80 + "\n")

def main():
    scripts_dir = './scripts'
    all_best_results = {'meld': None, 'iemocap': None}
    baselines = {'meld': {'acc': 68.05, 'f1': 66.83}, 'iemocap': {'acc': 75.48, 'f1': 75.47}}
    gpu_counter = 0

    all_scanned_paths = [] 

    print(f"🔍 Scanning scripts in {scripts_dir}...\n")
    sh_files = glob.glob(os.path.join(scripts_dir, "*.sh"))
    sh_files = [f for f in sh_files if not os.path.basename(f).startswith("rerun_")]

    for sh_path in sh_files:
        parser = ScriptParser(sh_path)
        if not parser.valid: continue
        if not os.path.exists(parser.base_dir): continue

        print(f"📂 Analyzing: {os.path.basename(sh_path)} (Dir: {parser.base_dir})")
        actual_subdirs = set(os.listdir(parser.base_dir))
        expected_combos = parser.generate_combinations()
        results_data = []
        missing_combos = []

        debug_printed = False 

        for combo in expected_combos:
            expected_folder = combo['folder']
            
            if expected_folder in actual_subdirs:
                full_path = os.path.join(parser.base_dir, expected_folder)
                all_scanned_paths.append(full_path) 
                
                log_path = os.path.join(full_path, 'log')
                res = scan_log_for_best(log_path)
                if res:
                    res['folder'] = expected_folder
                    res['full_path'] = full_path 
                    res['type'] = 'meld' if 'meld' in expected_folder.lower() else 'iemocap'
                    
                    # === 新增：保存参数组合到结果中 ===
                    res['loop_vars'] = combo.get('loop_vars', {}) 
                    # ================================
                    
                    results_data.append(res)
                else:
                    missing_combos.append(combo)
            else:
                if not debug_printed and len(actual_subdirs) > 0:
                    print(f"\n[INFO] Missing Experiment in {os.path.basename(sh_path)}")
                    print(f"  Target Folder NOT Found: {expected_folder}")
                    closest = difflib.get_close_matches(expected_folder, list(actual_subdirs), n=1)
                    if closest:
                        print(f"  (Reference) Closest existing folder: {closest[0]}")
                        exp_parts = expected_folder.split('-')
                        act_parts = closest[0].split('-')
                        diffs = []
                        for e, a in zip(exp_parts, act_parts):
                            if e != a: diffs.append(f"'{e}' vs '{a}'")
                        if diffs:
                            print(f"  Reason: The target experiment hasn't run yet. Diff with existing: {', '.join(diffs)}")
                    print("-" * 60 + "\n")
                    debug_printed = True
                
                missing_combos.append(combo)

        if results_data:
            results_data.sort(key=lambda x: x['sum'], reverse=True)
            
            # === 修改：格式化输出，增加参数列，全长文件夹名 ===
            print(f"{'Params (Dynamic)':<40} | {'Acc':<6} | {'F1':<6} | {'Diff':<12} | {'Full Folder Name'}")
            print("-" * 180)
            
            for res in results_data:
                db = res['type']
                diff_acc = res['acc'] - baselines[db]['acc']
                diff_f1 = res['f1'] - baselines[db]['f1']
                
                # 构建参数字符串 (如 "gat=2, fw=1.0")
                loop_vars = res.get('loop_vars', {})
                if loop_vars:
                    param_str = ", ".join([f"{k}={v}" for k, v in loop_vars.items()])
                else:
                    param_str = "Static Only"
                
                # 直接打印完整文件夹名
                print(f"{param_str:<40} | {res['acc']:<6.2f} | {res['f1']:<6.2f} | {diff_acc:+.1f}/{diff_f1:+.1f}   | {res['folder']}")
                
                if all_best_results[db] is None or res['sum'] > all_best_results[db]['sum']:
                    all_best_results[db] = res
                    all_best_results[db]['source'] = os.path.basename(sh_path)

        if missing_combos:
            print(f"⚠️  Missing {len(missing_combos)}/{len(expected_combos)} experiments.")
            if parser.command_template:
                gpu = gpu_counter % 4
                rerun_path = create_template_rerun(parser, missing_combos, gpu)
                if rerun_path:
                    print(f"✅ Generated Rerun: {rerun_path} (GPU {gpu})")
                    gpu_counter += 1
            else:
                print("❌ Could not extract command template from script.")
        else:
            print("✅ All matched.")
        print("")

    print("\n" + " 🏆 全局历史最优 (GLOBAL BEST) ".center(80, "="))
    for db in ['meld', 'iemocap']:
        res = all_best_results[db]
        if res:
            base = baselines[db]
            print(f"[{db.upper()}] Best Sum: {res['sum']:.2f} (Acc: {res['acc']:.2f}, F1: {res['f1']:.2f})")
            print(f"   Source: {res.get('source', 'N/A')}")
            # print(f"   Folder: {res['folder']}") # 文件夹名太长，这里可以不打，上面列表里有
            print(f"   Params: {res.get('loop_vars', {})}")
            print(f"   vs Baseline: Acc {res['acc']-base['acc']:+.2f}, F1 {res['f1']-base['f1']:+.2f}")
        else:
            print(f"[{db.upper()}] No valid logs found.")
    print("=" * 80 + "\n")

    cleanup_checkpoints(all_scanned_paths, all_best_results)

if __name__ == "__main__":
    main()