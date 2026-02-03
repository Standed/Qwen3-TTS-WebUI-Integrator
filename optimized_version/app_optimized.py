import os
import sys
import json
import re
import csv
import zipfile
import threading
import queue
import time
import uuid
import gradio as gr
from dataclasses import asdict
from datetime import datetime

# --- Configuration & Setup ---
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(root_dir)

# Import model logic
try:
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel, VoiceClonePromptItem
except ImportError:
    print("Warning: qwen_tts library not found. Running in mock mode.")
    Qwen3TTSModel = None
    VoiceClonePromptItem = None

try:
    import torch
except Exception:
    torch = None

# Paths
MODELS_DIR = os.path.join(root_dir, "models")
BASE_MODEL_PATH = os.path.join(MODELS_DIR, "Qwen3-TTS-12Hz-1.7B-Base")
VOICE_DESIGN_MODEL_PATH = os.path.join(MODELS_DIR, "Qwen3-TTS-12Hz-1.7B-VoiceDesign")
CUSTOM_VOICE_MODEL_PATH = os.path.join(MODELS_DIR, "Qwen3-TTS-12Hz-1.7B-CustomVoice")
SAVED_VOICES_DIR = os.path.join(root_dir, "saved_voices")
OUTPUT_DIR = os.path.join(current_dir, "outputs")
DICT_CONFIG_PATH = os.path.join(current_dir, "replacement_dict.txt")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SAVED_VOICES_DIR, exist_ok=True)

# Global State
task_queue = queue.Queue()
history_data = []
history_lock = threading.Lock()
cancelled_task_ids = set()
selected_task_id = None
current_model_type = None
loaded_model = None
role_rows_cache = []

# --- Metadata Helpers ---
FALLBACK_LANGS = ["auto", "chinese", "english", "japanese", "korean"]
FALLBACK_SPEAKERS = ["aiden", "vivian", "serena"]

KNOWN_SPEAKER_INFO = {
    "serena": "苏瑶 Serena (女/中文)",
    "uncle_fu": "福伯 Uncle Fu (男/中文-中老年)",
    "vivian": "十三 Vivian (女/中文-知性)",
    "aiden": "Aiden (男/英文)",
    "ryan": "Ryan (男/英文)",
    "ono_anna": "小野杏 (女/日语)",
    "sohee": "素熙 (女/韩语)",
    "dylan": "晓东 (男/北京话)",
    "eric": "程川 (男/四川话)",
}

def _title_case_display(s: str) -> str:
    s_lower = str(s).lower().strip()
    if s_lower in KNOWN_SPEAKER_INFO:
        return KNOWN_SPEAKER_INFO[s_lower]
    
    s = (s or "").strip().replace("_", " ")
    return " ".join([w[:1].upper() + w[1:] if w else "" for w in s.split()])

def _build_choices_and_map(items):
    display = [_title_case_display(x) for x in items]
    mapping = {d: r for d, r in zip(display, items)}
    return display, mapping

def _read_model_config(model_path):
    config_path = os.path.join(model_path, "config.json")
    if not os.path.exists(config_path):
        return None
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Failed to read config: {config_path} ({e})")
        return None

def _collect_languages(model_path):
    cfg = _read_model_config(model_path)
    if not cfg:
        return list(FALLBACK_LANGS)
    talker = cfg.get("talker_config", {})
    lang_map = talker.get("codec_language_id", {}) or {}
    languages = []
    for k in lang_map.keys():
        if "dialect" in str(k).lower():
            continue
        languages.append(k)
    if "auto" not in [str(x).lower() for x in languages]:
        languages.insert(0, "auto")
    else:
        languages = [x for x in languages if str(x).lower() != "auto"]
        languages.insert(0, "auto")
    return languages

def _collect_speakers(model_path):
    cfg = _read_model_config(model_path)
    if not cfg:
        return list(FALLBACK_SPEAKERS)
    talker = cfg.get("talker_config", {})
    spk_map = talker.get("spk_id", {}) or {}
    return list(spk_map.keys())

BASE_LANG_CHOICES, BASE_LANG_MAP = _build_choices_and_map(_collect_languages(BASE_MODEL_PATH))
DESIGN_LANG_CHOICES, DESIGN_LANG_MAP = _build_choices_and_map(_collect_languages(VOICE_DESIGN_MODEL_PATH))
CUSTOM_LANG_CHOICES, CUSTOM_LANG_MAP = _build_choices_and_map(_collect_languages(CUSTOM_VOICE_MODEL_PATH))
CUSTOM_SPK_CHOICES, CUSTOM_SPK_MAP = _build_choices_and_map(_collect_speakers(CUSTOM_VOICE_MODEL_PATH))

DEFAULT_LANG_DISPLAY_BASE = "Auto"
if DEFAULT_LANG_DISPLAY_BASE not in BASE_LANG_CHOICES and BASE_LANG_CHOICES:
    DEFAULT_LANG_DISPLAY_BASE = BASE_LANG_CHOICES[0]
DEFAULT_LANG_DISPLAY_DESIGN = "Auto"
if DEFAULT_LANG_DISPLAY_DESIGN not in DESIGN_LANG_CHOICES and DESIGN_LANG_CHOICES:
    DEFAULT_LANG_DISPLAY_DESIGN = DESIGN_LANG_CHOICES[0]
DEFAULT_LANG_DISPLAY_CUSTOM = "Auto"
if DEFAULT_LANG_DISPLAY_CUSTOM not in CUSTOM_LANG_CHOICES and CUSTOM_LANG_CHOICES:
    DEFAULT_LANG_DISPLAY_CUSTOM = CUSTOM_LANG_CHOICES[0]
DEFAULT_CUSTOM_SPK = CUSTOM_SPK_CHOICES[0] if CUSTOM_SPK_CHOICES else None
DEFAULT_REPLACEMENTS = "给予 ji3yu3\n数数 shu3shu4\n朴树 pu3shu4\n贾平凹 jia3ping2wa1"

# --- Helpers ---
def get_saved_voices():
    if not os.path.exists(SAVED_VOICES_DIR):
        return []
    exts = (".wav", ".mp3", ".ogg", ".flac", ".pt")
    files = [f for f in os.listdir(SAVED_VOICES_DIR) if f.lower().endswith(exts)]
    files.sort(key=lambda x: (0 if x.lower().endswith(".pt") else 1, x.lower()))
    return files

def get_saved_voice_choices():
    choices = []
    for name in get_saved_voices():
        label = os.path.splitext(name)[0]
        choices.append((label, name))
    return choices

def _short_label(text, max_len=20):
    t = (text or "").strip()
    if len(t) <= max_len:
        return t
    return t[:max_len] + "..."

def _display_language(lang):
    if not lang:
        return "Auto"
    return _title_case_display(str(lang))

def _normalize_language(lang_disp, lang_map):
    if not lang_disp:
        return None
    raw = lang_map.get(lang_disp, lang_disp)
    if raw is None:
        return None
    if str(raw).lower() == "auto":
        return None
    return raw

def _normalize_speaker(spk_disp):
    if not spk_disp:
        return None
    return CUSTOM_SPK_MAP.get(spk_disp, spk_disp)

def _read_text_file(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, "r", encoding="gbk", errors="ignore") as f:
            return f.read()

def _read_text_from_bytes(data: bytes):
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("gbk", errors="ignore")

def _sanitize_filename_from_txt(name):
    # Remove punctuation for single txt mode; keep letters/numbers/CJK/underscore/hyphen
    cleaned = re.sub(r"[^\w\u4e00-\u9fff-]+", "", name)
    cleaned = cleaned.strip("_-")
    return cleaned or "text"

def _collect_text_jobs(file_input, text_input):
    jobs = []
    if file_input:
        path = file_input.name if hasattr(file_input, "name") else str(file_input)
        if str(path).lower().endswith(".zip"):
            with zipfile.ZipFile(path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    if not info.filename.lower().endswith(".txt"):
                        continue
                    base = os.path.splitext(os.path.basename(info.filename))[0]
                    raw = zf.read(info.filename)
                    content = _read_text_from_bytes(raw).strip()
                    if not content:
                        continue
                    jobs.append((base, content))
        else:
            content = _read_text_file(path).strip()
            if content:
                base = os.path.splitext(os.path.basename(path))[0]
                base = _sanitize_filename_from_txt(base)
                jobs.append((base, content))
    elif text_input and str(text_input).strip():
        text = str(text_input).strip()
        jobs.append((_short_label(text, max_len=20), text))
    return jobs

def _is_prompt_file(filename):
    return str(filename).lower().endswith(".pt")

def _safe_filename(name, default_prefix="voice_prompt"):
    n = (name or "").strip()
    if not n:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        n = f"{default_prefix}_{ts}"
    bad = '<>:"/\\|?*'
    for ch in bad:
        n = n.replace(ch, "_")
    return n

def _unique_path(dir_path, base_name, ext):
    base = _safe_filename(base_name)
    if not base.lower().endswith(ext):
        base = base + ext
    out = os.path.join(dir_path, base)
    if not os.path.exists(out):
        return out
    stem = os.path.splitext(base)[0]
    for i in range(1, 1000):
        candidate = os.path.join(dir_path, f"{stem}_{i}{ext}")
        if not os.path.exists(candidate):
            return candidate
    raise RuntimeError("无法生成唯一文件名")

def load_voice_prompt(path):
    if torch is None:
        raise RuntimeError("torch is not available, cannot load .pt voice prompt.")
    try:
        # PyTorch 2.6+ 默认开启 weights_only=True，会导致无法加载 VoiceClonePromptItem 自定义类
        # 这里显式设为 False 以允许加载本地信任的音色文件
        data = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # 兼容旧版 PyTorch (没有 weights_only 参数)
        data = torch.load(path, map_location="cpu")
    items = None
    if isinstance(data, dict) and "items" in data:
        items = data.get("items")
    elif isinstance(data, list):
        items = data
    if items is not None:
        if VoiceClonePromptItem is not None and items and isinstance(items[0], dict):
            converted = []
            for d in items:
                ref_code = d.get("ref_code", None)
                if ref_code is not None and not torch.is_tensor(ref_code):
                    ref_code = torch.tensor(ref_code)
                ref_spk = d.get("ref_spk_embedding", None)
                if ref_spk is not None and not torch.is_tensor(ref_spk):
                    ref_spk = torch.tensor(ref_spk)
                converted.append(
                    VoiceClonePromptItem(
                        ref_code=ref_code,
                        ref_spk_embedding=ref_spk,
                        x_vector_only_mode=bool(d.get("x_vector_only_mode", False)),
                        icl_mode=bool(d.get("icl_mode", not bool(d.get("x_vector_only_mode", False)))),
                        ref_text=d.get("ref_text", None),
                    )
                )
            return converted
        return items
    if isinstance(data, dict) and all(k in data for k in ("ref_code", "ref_spk_embedding", "x_vector_only_mode", "icl_mode")):
        return data
    return data

def save_voice_prompt(ref_audio, ref_text, xvec_only, name_hint):
    if Qwen3TTSModel is None:
        raise RuntimeError("模型未加载")
    if torch is None:
        raise RuntimeError("torch 不可用，无法保存音色")
    if not ref_audio:
        raise ValueError("缺少参考音频")
    ref_text_clean = (ref_text or "").strip()
    if (not xvec_only) and not ref_text_clean:
        raise ValueError("未勾选 x-vector only 时必须填写参考文本")
    model = get_model("base")
    items = model.create_voice_clone_prompt(
        ref_audio=ref_audio,
        ref_text=ref_text_clean or None,
        x_vector_only_mode=bool(xvec_only),
    )
    payload = {"items": [asdict(it) for it in items]}
    if (not name_hint) and isinstance(ref_audio, str):
        base = os.path.splitext(os.path.basename(ref_audio))[0]
        name_hint = base
    out_path = _unique_path(SAVED_VOICES_DIR, name_hint, ".pt")
    torch.save(payload, out_path)
    return out_path

def _format_bytes(num):
    try:
        num = float(num)
    except Exception:
        return ""
    for unit in ["B", "KB", "MB", "GB"]:
        if num < 1024.0:
            return f"{num:.1f}{unit}"
        num /= 1024.0
    return f"{num:.1f}TB"

def load_dict_config(default_text=""):
    if not os.path.exists(DICT_CONFIG_PATH):
        return default_text
    try:
        with open(DICT_CONFIG_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    except UnicodeDecodeError:
        with open(DICT_CONFIG_PATH, "r", encoding="gbk", errors="ignore") as f:
            return f.read().strip()

def save_dict_config(text):
    with open(DICT_CONFIG_PATH, "w", encoding="utf-8") as f:
        f.write(text or "")

def list_role_rows(filter_text=""):
    rows = []
    needle = (filter_text or "").strip().lower()
    for name in get_saved_voices():
        if needle and needle not in name.lower():
            continue
        path = os.path.join(SAVED_VOICES_DIR, name)
        typ = "Prompt(.pt)" if _is_prompt_file(name) else "Audio"
        size = _format_bytes(os.path.getsize(path)) if os.path.exists(path) else ""
        mtime = ""
        if os.path.exists(path):
            mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(path)))
        rows.append([name, typ, size, mtime])
    return rows

def rename_role_file(old_name, new_name):
    if not old_name or not new_name:
        raise ValueError("名称不能为空")
    old_path = os.path.join(SAVED_VOICES_DIR, old_name)
    if not os.path.exists(old_path):
        raise FileNotFoundError("原文件不存在")
    ext = os.path.splitext(old_name)[1]
    if not new_name.lower().endswith(ext.lower()):
        new_name = new_name + ext
    new_name = _safe_filename(new_name)
    new_path = os.path.join(SAVED_VOICES_DIR, new_name)
    if os.path.exists(new_path):
        raise FileExistsError("目标名称已存在")
    os.rename(old_path, new_path)
    return new_name

def delete_role_file(name):
    if not name:
        raise ValueError("名称不能为空")
    path = os.path.join(SAVED_VOICES_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError("文件不存在")
    os.remove(path)

# Initialize role cache
role_rows_cache = list_role_rows()

# --- Model Management ---
def get_model(model_type):
    global current_model_type, loaded_model
    if Qwen3TTSModel is None: return None
    
    if loaded_model is not None and current_model_type == model_type:
        return loaded_model
    
    if loaded_model is not None:
        del loaded_model
        if torch is not None and hasattr(torch, "cuda"):
            torch.cuda.empty_cache()
    
    path = ""
    if model_type == "base":
        path = BASE_MODEL_PATH
    elif model_type == "design":
        path = VOICE_DESIGN_MODEL_PATH
    elif model_type == "custom":
        path = CUSTOM_VOICE_MODEL_PATH
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Model path not found: {path}")
    
    print(f"Loading model: {model_type} from {path}")
    
    # Force loading to CUDA or CPU directly to avoid meta device issues
    device = "cuda" if torch and torch.cuda.is_available() else "cpu"
    
    print(f"\n{'='*40}")
    print(f"   [硬件及算力设备检测] 正在使用: {device.upper()}")
    if device == "cpu":
        print(f"   [⚠️ 性能警告] 检测到正在使用 CPU 进行推理！")
        print(f"   [原因分析] 1. 显卡驱动未安装 (请安装最新驱动)")
        print(f"             2. 显卡型号太新，旧版 Torch 不支持")
        print(f"             3. 这不是一张 NVIDIA 显卡")
        print(f"   [后果] 语音生成速度将比显卡慢 10-50 倍")
    else:
        try:
            props = torch.cuda.get_device_properties(0)
            print(f"   [显卡型号] {props.name}")
            print(f"   [显存容量] {props.total_memory / 1024**3:.2f} GB")
        except:
            pass
    print(f"{'='*40}\n")

    # Using device_map="auto" sometimes leaves tensors on "meta" device with certain accelerate versions
    # We will try loading directly.
    try:
        loaded_model = Qwen3TTSModel.from_pretrained(path, device_map=device)
    except Exception:
         # Fallback to auto if direct device fails
        loaded_model = Qwen3TTSModel.from_pretrained(path, device_map="auto")
        
    current_model_type = model_type
    return loaded_model

# --- Task Processing Logic ---
def process_text_replacement(text, replacement_text):
    if not replacement_text: return text
    lines = replacement_text.strip().split('\n')
    for line in lines:
        parts = line.split()
        if len(parts) >= 2:
            target = parts[0]
            replacement = parts[1]
            text = text.replace(target, replacement)
    return text

def worker_loop():
    while True:
        try:
            task = task_queue.get(timeout=1)
        except queue.Empty:
            continue

        task_id = task.get("id")
        with history_lock:
            if task_id in cancelled_task_ids:
                for item in history_data:
                    if item.get("ID") == task_id:
                        item["状态 (Status)"] = "已取消 (Canceled)"
                        break
                cancelled_task_ids.discard(task_id)
                task_queue.task_done()
                continue
            
        update_history_status(task_id, "进行中 (Processing)")
        
        try:
            # Preprocess Text
            final_text = process_text_replacement(task['text'], task['replacements'])

            with history_lock:
                if task_id in cancelled_task_ids:
                    for item in history_data:
                        if item.get("ID") == task_id:
                            item["状态 (Status)"] = "已取消 (Canceled)"
                            break
                    cancelled_task_ids.discard(task_id)
                    task_queue.task_done()
                    continue
            
            model_type = task['type']
            model = get_model(model_type)
            
            wav = None
            sr = 24000
            
            # Seed
            seed = int(task.get('seed', -1))
            if seed != -1:
                if torch is not None:
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)

            language = task.get('language', None)
            if isinstance(language, str) and language.lower() == "auto":
                language = None
            
            if model:
                if model_type == 'base':
                    ref = task.get('ref_audio')
                    voice_prompt = task.get('voice_prompt')
                    voice_prompt_path = task.get('voice_prompt_path')
                    if voice_prompt is None and voice_prompt_path:
                        voice_prompt = load_voice_prompt(voice_prompt_path)
                    if voice_prompt is not None:
                        w, sr = model.generate_voice_clone(
                            text=[final_text],
                            voice_clone_prompt=voice_prompt,
                            language=language
                        )
                    else:
                        w, sr = model.generate_voice_clone(
                            text=[final_text],
                            ref_audio=ref,
                            ref_text=task.get('ref_text'),
                            x_vector_only_mode=bool(task.get('x_vector_only', False)),
                            language=language
                        )
                    wav = w[0]
                elif model_type == 'design':
                    w, sr = model.generate_voice_design(
                        text=[final_text],
                        instruct=task['instruct'],
                        language=language
                    )
                    wav = w[0]
                elif model_type == 'custom':
                    w, sr = model.generate_custom_voice(
                        text=[final_text],
                        speaker=task['speaker'],
                        instruct=task.get('instruct', ''),
                        language=language
                    )
                    wav = w[0]
            else:
                # Mock
                import numpy as np
                sr = 24000
                wav = np.random.uniform(-0.1, 0.1, sr * 3).astype(np.float32)
                time.sleep(2)
            
            import soundfile as sf
            output_name = task.get("output_name") or task_id
            filepath = _unique_path(OUTPUT_DIR, output_name, ".wav")
            sf.write(filepath, wav, sr)
            
            update_history_status(task_id, "完成 (Done)", filepath)
            
        except Exception as e:
            print(f"Task failed: {e}")
            update_history_status(task_id, f"失败: {str(e)}")
        
        task_queue.task_done()

threading.Thread(target=worker_loop, daemon=True).start()

# --- Data Helpers ---
MODE_TO_TYPE = {
    "声音克隆": "base",
    "语音设计": "design",
    "情绪控制": "custom",
    "音色复刻": "custom",
}

def add_task_wrapper(mode, text, voice_label, **kwargs):
    if not text or not str(text).strip():
        return gr.update(), "文本不能为空"
    task_id = str(uuid.uuid4())[:8]
    lang_display = _display_language(kwargs.get("language", None))
    created_at = datetime.now().strftime("%H:%M:%S")
    output_name = kwargs.get("output_name")
    text_display = text[:30]
    if output_name and output_name not in text_display:
        text_display = f"{text_display} [{output_name}]"
    
    entry = {
        "ID": task_id,
        "人物/音色 (Voice)": voice_label,
        "模式 (Mode)": mode,
        "语言 (Lang)": lang_display,
        "时间 (Time)": created_at,
        "状态 (Status)": "等待中 (Pending)",
        "文本内容 (Text)": text_display,
        "输出文件 (File)": "",
        "_full_text": text,
        "_filepath": None
    }
    with history_lock:
        history_data.insert(0, entry)
    
    task_type = MODE_TO_TYPE.get(mode, "custom")
    task = {'id': task_id, 'type': task_type, 'text': text, **kwargs}
    entry["_task"] = dict(task)
    entry["_voice_label"] = voice_label
    entry["_mode"] = mode
    task_queue.put(task)
    return refresh_table(), "已加入队列"

def update_history_status(task_id, status, filepath=None):
    with history_lock:
        for item in history_data:
            if item['ID'] == task_id:
                item['状态 (Status)'] = status
                if filepath:
                    item['输出文件 (File)'] = os.path.basename(filepath)
                    item['_filepath'] = filepath
                break

def refresh_table():
    with history_lock:
        return [[
            item["ID"],
            item["人物/音色 (Voice)"],
            item["模式 (Mode)"],
            item["语言 (Lang)"],
            item["时间 (Time)"],
            item["状态 (Status)"],
            item["文本内容 (Text)"],
            item["输出文件 (File)"],
        ] for item in history_data]

def _find_entry_by_id(task_id):
    with history_lock:
        for item in history_data:
            if item["ID"] == task_id:
                return item
    return None

def cancel_task(task_id):
    if not task_id:
        return refresh_table()
    with history_lock:
        cancelled_task_ids.add(task_id)
        for item in history_data:
            if item["ID"] == task_id:
                if item["状态 (Status)"].startswith("完成"):
                    break
                if item["状态 (Status)"].startswith("失败"):
                    break
                if item["状态 (Status)"].startswith("已取消"):
                    break
                item["状态 (Status)"] = "已取消 (Canceled)"
                break
    return refresh_table()

def retry_task(task_id):
    entry = _find_entry_by_id(task_id)
    if not entry:
        return refresh_table()
    task = entry.get("_task", None)
    if not task:
        gr.Warning("任务信息缺失，无法重试")
        return refresh_table()
    voice_label = entry.get("_voice_label", "重试")
    mode = entry.get("_mode", "声音克隆")
    text = entry.get("_full_text", "")
    return add_task_wrapper(mode, text, voice_label, **{k: v for k, v in task.items() if k not in ("id", "type", "text")})[0]

def clear_finished():
    with history_lock:
        keep = []
        for item in history_data:
            status = item.get("状态 (Status)", "")
            if status.startswith("完成") or status.startswith("失败") or status.startswith("已取消"):
                continue
            keep.append(item)
        history_data.clear()
        history_data.extend(keep)
    return refresh_table()

def clear_all():
    with history_lock:
        history_data.clear()
        cancelled_task_ids.clear()
    return refresh_table()

def export_history():
    out_path = _unique_path(OUTPUT_DIR, "task_history", ".csv")
    with history_lock:
        rows = list(history_data)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "人物/音色", "模式", "语言", "时间", "状态", "文本内容", "输出文件"])
        for item in rows:
            writer.writerow([
                item.get("ID", ""),
                item.get("人物/音色 (Voice)", ""),
                item.get("模式 (Mode)", ""),
                item.get("语言 (Lang)", ""),
                item.get("时间 (Time)", ""),
                item.get("状态 (Status)", ""),
                item.get("文本内容 (Text)", ""),
                item.get("输出文件 (File)", ""),
            ])
    return out_path

def on_select_row(evt: gr.SelectData):
    with history_lock:
        if evt.index[0] < len(history_data):
            item = history_data[evt.index[0]]
            return item['_filepath'], item['_full_text'], item['_filepath'], item['ID']
    return None, "", None, ""

# --- UI Definitions ---
theme = gr.themes.Soft(
    primary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Noto Sans"), "Arial", "sans-serif"],
)

custom_css = """
footer {visibility: hidden;}
.gradio-container { 
  max-width: 1600px !important;
  margin: 0 auto;
  background-color: #f8fafc;
}
/* Title Styling */
.gradio-container h1, .gradio-container .markdown-text h1 {
  text-align: center;
  color: #1e293b;
  font-size: 2.5rem !important; /* Larger font */
  margin-bottom: 0.5rem;
}
.gradio-container .markdown-text p {
  text-align: center;
  color: #64748b;
  font-size: 1rem;
}

/* Card-like styling for blocks */
.gradio-container .block.gr-panel {
  background: white;
  border-radius: 12px;
  box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
  border: 1px solid #e2e8f0;
  margin-bottom: 16px; 
  padding: 16px;
}
.gradio-container .tabs { 
    margin-bottom: 20px; 
}
/* Enhance buttons */
.gradio-container button.primary {
  background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
  border: none !important;
  color: white !important;
  font-weight: 600;
  transition: transform 0.1s;
}
.gradio-container button.primary:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
}
/* Table enhancements */
.gradio-container .gr-dataframe {
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid #e2e8f0;
}
"""

with gr.Blocks(theme=theme, title="AI语音生成 Qwen3-TTS", css=custom_css) as app:
    
    gr.Markdown("# AI语音生成 Qwen3-TTS")
    gr.Markdown("整合包作者是：西羊石AI视频 联系微信： 741375926")

    with gr.Row():
        # --- Left Column: Input Panel ---
        with gr.Column(scale=7):
            with gr.Tabs():
                # --- Tab 1: Voice Clone ---
                with gr.Tab("⚡ 声音克隆"):
                    # 1. Text Input (Top Priority)
                    gr.Markdown("### 1. 输入文本 (Text Input)")
                    with gr.Tabs():
                        with gr.Tab("✍️ 单条文本输入"):
                            vc_text = gr.Textbox(label="待合成文本", lines=6, placeholder="在此输入需要生成的文本...")
                        with gr.Tab("📂 批量文件上传"):
                            gr.Markdown("支持 .txt 或 .zip(包含所有txt文件)。txt单个文件名将去除标点作为输出名；zip保留文件名标点")
                            vc_file = gr.File(label="上传TXT/ZIP文件", file_types=[".txt", ".zip"])
                            
                    # 2. Voice Tone & Parameters
                    gr.Markdown("### 2. 音色配置 (Voice Configuration)")
                    with gr.Row():
                        with gr.Column(scale=1):
                            vc_source_type = gr.Radio(["上传参考音频", "使用已存音色"], value="上传参考音频", label="音色来源", show_label=True)
                            
                            # Group 1: Upload
                            with gr.Group(visible=True) as grp_upload:
                                vc_ref_audio = gr.Audio(label="上传/录制音频", type="filepath", sources=["upload", "microphone"])
                            
                            # Group 2: Saved
                            with gr.Group(visible=False) as grp_saved:
                                with gr.Row():
                                    vc_saved_dropdown = gr.Dropdown(choices=get_saved_voice_choices(), label="已存音色", scale=4)
                                    vc_refresh_btn = gr.Button("🔄", scale=1, min_width=10)
                                vc_saved_preview = gr.Audio(label="预览", type="filepath", interactive=False)

                        with gr.Column(scale=1):
                            vc_ref_text = gr.Textbox(label="参考文本", placeholder="未勾选 x-vector only 时必填", lines=2)
                            vc_xvec_only = gr.Checkbox(label="仅用说话人向量 (x-vector only)", value=False)
                            
                            with gr.Row():
                                vc_lang = gr.Dropdown(choices=BASE_LANG_CHOICES, value=DEFAULT_LANG_DISPLAY_BASE, label="目标语言")
                                vc_size = gr.Dropdown(["1.7B"], value="1.7B", label="模型", interactive=False)
                            
                            vc_seed = gr.Number(label="随机种子", value=-1)
                    
                    with gr.Accordion("更多设置 (角色保存/多音字)", open=False):
                        with gr.Row():
                            vc_role_name = gr.Textbox(label="角色名称", placeholder="保存音色时使用")
                            vc_save_btn = gr.Button("💾 保存到角色库")
                        
                        vc_replacements = gr.Textbox(
                            label="多音字替换",
                            value=load_dict_config(DEFAULT_REPLACEMENTS),
                            placeholder="给予 ji3yu3 (每行一个)",
                            lines=4
                        )
                        vc_save_dict_btn = gr.Button("💾 保存字典")

                    # 3. Add Button
                    vc_add = gr.Button("➕ 添加到任务队列", variant="primary")

                # --- Tab 2: Voice Design ---
                with gr.Tab("🎨 语音设计"):
                    # 1. Text Input
                    gr.Markdown("### 1. 输入文本")
                    with gr.Tabs():
                        with gr.Tab("✍️ 单条文本输入"):
                            vd_text = gr.Textbox(label="待合成文本", lines=6, placeholder="在此输入需要生成的文本...")
                        with gr.Tab("📂 批量文件上传"):
                            vd_file = gr.File(label="上传TXT/ZIP文件", file_types=[".txt", ".zip"])
                            
                    # 2. Config
                    gr.Markdown("### 2. 风格配置")
                    with gr.Row():
                         with gr.Column(scale=1):
                            vd_instruct = gr.Textbox(label="风格指令 (Prompt)", placeholder="例如：非常愤怒，生气，暴怒，女生", lines=3)
                         with gr.Column(scale=1):
                            with gr.Row():
                                vd_lang = gr.Dropdown(choices=DESIGN_LANG_CHOICES, value=DEFAULT_LANG_DISPLAY_DESIGN, label="语言")
                                vd_size = gr.Dropdown(["1.7B"], value="1.7B", label="模型", interactive=False)
                            vd_seed = gr.Number(label="随机种子", value=-1)

                    with gr.Accordion("更多设置 (多音字)", open=False):
                        vd_replacements = gr.Textbox(
                            label="多音字替换",
                            value=load_dict_config(DEFAULT_REPLACEMENTS),
                            lines=4
                        )
                        vd_save_dict_btn = gr.Button("💾 保存字典")

                    # 3. Add Button
                    vd_add = gr.Button("➕ 添加到任务队列", variant="primary")

                # --- Tab 3: Custom Voice ---
                with gr.Tab("🎭 情绪控制"):
                    # 1. Text Input
                    gr.Markdown("### 1. 输入文本")
                    with gr.Tabs():
                        with gr.Tab("✍️ 单条文本输入"):
                            cv_text = gr.Textbox(label="待合成文本", value="让这个世界全部都化为灰烬吧！！！！", lines=6)
                        with gr.Tab("📂 批量文件上传"):
                            cv_file = gr.File(label="上传TXT/ZIP文件", file_types=[".txt", ".zip"])

                    # 2. Config
                    gr.Markdown("### 2. 角色配置")
                    with gr.Row():
                        with gr.Column(scale=1):
                            cv_speaker = gr.Dropdown(
                                choices=CUSTOM_SPK_CHOICES,
                                value=DEFAULT_CUSTOM_SPK,
                                allow_custom_value=not bool(CUSTOM_SPK_CHOICES),
                                label="预设说话人"
                            )
                            cv_instruct = gr.Textbox(label="情绪/风格指令", placeholder="例如：非常愤怒，生气", lines=1)
                        with gr.Column(scale=1):
                            with gr.Row():
                                cv_lang = gr.Dropdown(choices=CUSTOM_LANG_CHOICES, value=DEFAULT_LANG_DISPLAY_CUSTOM, label="语言")
                                cv_size = gr.Dropdown(["1.7B"], value="1.7B", label="模型", interactive=False)
                            cv_seed = gr.Number(label="随机种子", value=-1)
                    
                    with gr.Accordion("更多设置 (多音字)", open=False):
                        cv_replacements = gr.Textbox(
                            label="多音字替换",
                            value=load_dict_config(DEFAULT_REPLACEMENTS),
                            lines=4
                        )
                        cv_save_dict_btn = gr.Button("💾 保存字典")
                    
                    # 3. Add Button
                    cv_add = gr.Button("➕ 添加到任务队列", variant="primary")

                # --- Tab 4: Role Management ---
                with gr.Tab("🧩 角色管理"):
                    with gr.Row():
                        with gr.Column(scale=2):
                            role_filter = gr.Textbox(label="搜索角色/音色", placeholder="输入关键字过滤")
                        with gr.Column(scale=1):
                            role_refresh_btn = gr.Button("🔄 刷新")

                    role_table = gr.Dataframe(
                        headers=["名称", "类型", "大小", "修改时间"],
                        datatype=["str", "str", "str", "str"],
                        interactive=False,
                        value=list_role_rows()
                    )

                    with gr.Row():
                        with gr.Column(scale=2):
                            role_preview = gr.Audio(label="音色预览(仅音频)", type="filepath", interactive=False)
                        with gr.Column(scale=2):
                            role_new_name = gr.Textbox(label="重命名为", placeholder="不需要扩展名")
                            role_rename_btn = gr.Button("✏️ 重命名")
                            role_delete_confirm = gr.Checkbox(label="确认删除", value=False)
                            role_delete_btn = gr.Button("🗑️ 删除")
                    role_selected_state = gr.State("")

        # --- Right Column: Task Monitor & Results ---
        with gr.Column(scale=5):
            gr.Markdown("### 📝 任务监控 (Queue)")
            
            with gr.Row():
                with gr.Column(scale=3):
                    result_audio = gr.Audio(label="生成结果", autoplay=False, type="filepath")
                    result_file = gr.File(label="文件下载", interactive=False)
                with gr.Column(scale=1): 
                    pass 

            timer = gr.Timer(value=2)
            task_table = gr.Dataframe(
                headers=["ID", "人物/音色", "模式", "语言", "时间", "状态", "文本内容", "输出文件"],
                datatype=["str", "str", "str", "str", "str", "str", "str", "str"],
                interactive=False,
                max_height=500
            )
            result_text = gr.TextArea(label="完整文本内容", visible=False) 
            selected_task_state = gr.State("")

            with gr.Row():
                task_cancel_btn = gr.Button("⛔ 取消")
                task_retry_btn = gr.Button("🔁 重试")
                task_clear_done_btn = gr.Button("🧹 清理")
            
            with gr.Row():
                task_clear_all_btn = gr.Button("🗑️ 清空")
                task_export_btn = gr.Button("⬇️ 导出")
            
            task_export_file = gr.File(label="导出表格", interactive=False, visible=True)

    # --- Promotional Image ---
    # Put this at the very bottom
    promo_image_path = os.path.join(current_dir, "asserts", "791da651-784d-4767-8f3c-f8b7b84517cd.png")
    if os.path.exists(promo_image_path):
        gr.Image(value=promo_image_path, show_label=False, container=False, interactive=False)
    else:
        print(f"Warning: Promo image not found at {promo_image_path}")

    # --- Interaction Logic ---
    
    # Toggle Audio Source
    def toggle_source(choice):
        if choice == "上传参考音频":
            return gr.update(visible=True), gr.update(visible=False)
        else:
            return gr.update(visible=False), gr.update(visible=True)
            
    vc_source_type.change(toggle_source, vc_source_type, [grp_upload, grp_saved])
    
    # Refresh Saved List
    def refresh_saved(current):
        choices = get_saved_voice_choices()
        values = [v for _, v in choices]
        value = current if current in values else (values[0] if values else None)
        preview = None
        if value and (not _is_prompt_file(value)):
            preview = os.path.join(SAVED_VOICES_DIR, value)
        return gr.update(choices=choices, value=value), gr.update(value=preview)
    vc_refresh_btn.click(refresh_saved, vc_saved_dropdown, [vc_saved_dropdown, vc_saved_preview])

    def update_saved_preview(name):
        if not name or _is_prompt_file(name):
            return gr.update(value=None)
        return gr.update(value=os.path.join(SAVED_VOICES_DIR, name))
    vc_saved_dropdown.change(update_saved_preview, vc_saved_dropdown, vc_saved_preview)

    def handle_save_voice(ref_audio, ref_text, xvec_only, name_hint):
        try:
            out_path = save_voice_prompt(ref_audio, ref_text, xvec_only, name_hint)
            saved_name = os.path.basename(out_path)
            choices = get_saved_voice_choices()
            gr.Info(f"已保存音色: {saved_name}")
            return gr.update(choices=choices, value=saved_name), gr.update(value=None)
        except Exception as e:
            gr.Warning(f"保存音色失败: {e}")
            return gr.update(), gr.update()
    vc_save_btn.click(handle_save_voice, [vc_ref_audio, vc_ref_text, vc_xvec_only, vc_role_name], [vc_saved_dropdown, vc_saved_preview])

    def handle_save_dict(rep_text):
        try:
            save_dict_config(rep_text)
            gr.Info("字典配置已保存")
        except Exception as e:
            gr.Warning(f"保存字典配置失败: {e}")
        return gr.update()
    vc_save_dict_btn.click(handle_save_dict, vc_replacements, vc_replacements)
    vd_save_dict_btn.click(handle_save_dict, vd_replacements, vd_replacements)
    cv_save_dict_btn.click(handle_save_dict, cv_replacements, cv_replacements)

    # Role management helpers
    def refresh_role_table(filter_text):
        global role_rows_cache
        role_rows_cache = list_role_rows(filter_text)
        return role_rows_cache

    def on_select_role(evt: gr.SelectData):
        if evt.index[0] < len(role_rows_cache):
            name = role_rows_cache[evt.index[0]][0]
            preview = None
            if name and (not _is_prompt_file(name)):
                preview = os.path.join(SAVED_VOICES_DIR, name)
            return name, gr.update(value=preview)
        return "", gr.update(value=None)

    def handle_rename_role(selected_name, new_name, filter_text):
        if not selected_name:
            gr.Warning("请先选择角色")
            dd, pv = refresh_saved(None)
            return gr.update(), dd, pv
        try:
            renamed = rename_role_file(selected_name, new_name)
            gr.Info(f"已重命名为: {renamed}")
            dd, pv = refresh_saved(renamed)
            return refresh_role_table(filter_text), dd, pv
        except Exception as e:
            gr.Warning(f"重命名失败: {e}")
            dd, pv = refresh_saved(selected_name)
            return gr.update(), dd, pv

    def handle_delete_role(selected_name, confirm, filter_text):
        if not selected_name:
            gr.Warning("请先选择角色")
            dd, pv = refresh_saved(None)
            return gr.update(), dd, pv
        if not confirm:
            gr.Warning("请勾选确认删除")
            dd, pv = refresh_saved(selected_name)
            return gr.update(), dd, pv
        try:
            delete_role_file(selected_name)
            gr.Info(f"已删除: {selected_name}")
            dd, pv = refresh_saved(None)
            return refresh_role_table(filter_text), dd, pv
        except Exception as e:
            gr.Warning(f"删除失败: {e}")
            dd, pv = refresh_saved(selected_name)
            return gr.update(), dd, pv

    role_refresh_btn.click(refresh_role_table, role_filter, role_table)
    role_filter.change(refresh_role_table, role_filter, role_table)
    role_table.select(on_select_role, None, [role_selected_state, role_preview])
    role_rename_btn.click(handle_rename_role, [role_selected_state, role_new_name, role_filter], [role_table, vc_saved_dropdown, vc_saved_preview])
    role_delete_btn.click(handle_delete_role, [role_selected_state, role_delete_confirm, role_filter], [role_table, vc_saved_dropdown, vc_saved_preview])

    # Add Task Logic (handling batch)
    def handle_add_vc(source_type, up_audio, saved_name, ref_text, xvec_only, lang_disp, seed, rep, text_input, file_input, role_name):
        language = _normalize_language(lang_disp, BASE_LANG_MAP)
        voice_label = ""
        ref_audio_path = None
        voice_prompt = None
        voice_prompt_path = None
        ref_text_clean = (ref_text or "").strip() or None
        role_clean = (role_name or "").strip()

        if source_type == "上传参考音频":
            if not up_audio:
                gr.Warning("请上传音频")
                return gr.update()
            ref_audio_path = up_audio
            voice_label = role_clean or "上传音频"
            if (not xvec_only) and not ref_text_clean:
                gr.Warning("未勾选 x-vector only 时必须填写参考文本")
                return gr.update()
        else:
            if not saved_name:
                gr.Warning("请选择已存音色")
                return gr.update()
            saved_path = os.path.join(SAVED_VOICES_DIR, saved_name)
            voice_label = os.path.splitext(saved_name)[0]
            if _is_prompt_file(saved_name):
                voice_prompt_path = saved_path
            else:
                ref_audio_path = saved_path
                if (not xvec_only) and not ref_text_clean:
                    gr.Warning("未勾选 x-vector only 时必须填写参考文本")
                    return gr.update()

        tasks_added = 0
        jobs = _collect_text_jobs(file_input, text_input)
        if jobs:
            for output_name, line in jobs:
                add_task_wrapper(
                    "声音克隆",
                    line,
                    voice_label,
                    ref_audio=ref_audio_path,
                    ref_text=ref_text_clean,
                    language=language,
                    seed=seed,
                    replacements=rep,
                    x_vector_only=xvec_only,
                    voice_prompt=voice_prompt,
                    voice_prompt_path=voice_prompt_path,
                    output_name=output_name,
                )
                tasks_added += 1
        else:
            gr.Warning("请输入文本或上传文件")
            return gr.update()
            
        gr.Info(f"成功添加 {tasks_added} 个任务")
        return refresh_table()

    def handle_add_vd(instruct, lang_disp, seed, rep, text_input, file_input):
        language = _normalize_language(lang_disp, DESIGN_LANG_MAP)
        voice_label = "语音设计"
        if instruct and str(instruct).strip():
            voice_label = "风格:" + _short_label(instruct, max_len=16)
        instruct_clean = (instruct or "").strip()
        tasks_added = 0
        jobs = _collect_text_jobs(file_input, text_input)
        if jobs:
            for output_name, line in jobs:
                add_task_wrapper(
                    "语音设计",
                    line,
                    voice_label,
                    instruct=instruct_clean,
                    language=language,
                    seed=seed,
                    replacements=rep,
                    output_name=output_name,
                )
                tasks_added += 1
        else:
            gr.Warning("请输入文本或上传文件")
            return gr.update()
        
        gr.Info(f"成功添加 {tasks_added} 个任务")
        return refresh_table()

    def handle_add_cv(speaker_disp, instruct, lang_disp, seed, rep, text_input, file_input):
        language = _normalize_language(lang_disp, CUSTOM_LANG_MAP)
        speaker = _normalize_speaker(speaker_disp)
        if not speaker:
            gr.Warning("请选择预设说话人")
            return gr.update()
        if CUSTOM_SPK_CHOICES and speaker not in CUSTOM_SPK_MAP.values():
            gr.Warning("选择的说话人不在模型预设中")
            return gr.update()
        voice_label = speaker_disp or (speaker or "预设说话人")
        instruct_clean = (instruct or "").strip()
        tasks_added = 0
        jobs = _collect_text_jobs(file_input, text_input)
        if jobs:
            for output_name, line in jobs:
                add_task_wrapper(
                    "情绪控制",
                    line,
                    voice_label,
                    speaker=speaker,
                    instruct=instruct_clean,
                    language=language,
                    seed=seed,
                    replacements=rep,
                    output_name=output_name,
                )
                tasks_added += 1
        else:
            gr.Warning("请输入文本或上传文件")
            return gr.update()
            
        gr.Info(f"成功添加 {tasks_added} 个任务")
        return refresh_table()

    vc_add.click(handle_add_vc, 
                 [vc_source_type, vc_ref_audio, vc_saved_dropdown, vc_ref_text, vc_xvec_only, vc_lang, vc_seed, vc_replacements, vc_text, vc_file, vc_role_name], 
                 [task_table])
                 
    vd_add.click(handle_add_vd,
                 [vd_instruct, vd_lang, vd_seed, vd_replacements, vd_text, vd_file],
                 [task_table])

    cv_add.click(handle_add_cv,
                 [cv_speaker, cv_instruct, cv_lang, cv_seed, cv_replacements, cv_text, cv_file],
                 [task_table])

    timer.tick(refresh_table, outputs=task_table)
    task_table.select(on_select_row, None, [result_audio, result_text, result_file, selected_task_state])

    task_cancel_btn.click(cancel_task, selected_task_state, task_table)
    task_retry_btn.click(retry_task, selected_task_state, task_table)
    task_clear_done_btn.click(clear_finished, None, task_table)
    task_clear_all_btn.click(clear_all, None, task_table)
    task_export_btn.click(export_history, None, task_export_file)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7865, inbrowser=True)
