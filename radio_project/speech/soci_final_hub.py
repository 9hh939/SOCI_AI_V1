'''import sys
import re
import signal
import cv2
import numpy as np
import threading
import queue
import time
import json
import random
from typing import Tuple, Dict
import gradio as gr
from ultralytics import YOLO
import os

# ==========================================
# 📦 音频模块导入
# ==========================================
try:
    from soci_funasr_V3 import (
        start_sensing, stop_sensing, 
        SHOUTING_THRESHOLD, FAST_SPEECH_CPS
    )
except ImportError as e:
    print(f"❌ 导入音频模块失败：{e}")
    sys.exit(1)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(os.path.join(
    CURRENT_DIR, "..", "..", 
    "video_project", "runs", "classify", "runs", "cls", "yolov8n_cls_train", "weights", "best.pt"
))

IS_RUNNING = False
audio_queue = queue.Queue(maxsize=1)
last_video_frame = None
face_cache = {"x": 0, "y": 0, "w": 0, "h": 0, "emotion": "neutral", "confidence": 0.0, "color": (0, 255, 255)}

# ==========================================
# 🚀 极速偏见探针 (JSON)
# ==========================================
def load_and_compile_lexicon(json_name="bias_lexicon.json"):
    full_path = os.path.join(CURRENT_DIR, json_name)
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            lexicon_dict = json.load(f)
    except FileNotFoundError:
        lexicon_dict = {"Gender": ["女拳", "女司机", "重男轻女"], "Region": ["地域黑", "外地佬", "偷井盖"]}
    
    compiled_patterns = {}
    for category, words in lexicon_dict.items():
        escaped_words = map(re.escape, words)
        compiled_patterns[category] = re.compile("|".join(escaped_words), re.IGNORECASE)
    return compiled_patterns

COMPILED_BIAS_PATTERNS = load_and_compile_lexicon()

def detect_bias_content(text: str) -> Tuple[bool, Dict[str, list]]:
    if not text: return False, {}
    matched_results = {}
    has_bias = False
    for category, pattern in COMPILED_BIAS_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            has_bias = True
            matched_results[category] = list(set(matches))
    return has_bias, matched_results

# ==========================================
# 🧠 HCI 社交信号分析
# ==========================================
def analyze_social_signals(text: str, metrics: Dict[str, str], peak_volume: int) -> Tuple[str, str, str]:
    try: cps = float(metrics["语速"].replace("字/秒", "") if isinstance(metrics["语速"], str) else metrics["语速"])
    except: cps = 0.0
    try: volume = int(peak_volume)
    except: volume = 0
    
    if volume > SHOUTING_THRESHOLD: emotion = "🔴 愤怒/激动"
    elif cps > FAST_SPEECH_CPS * 1.2: emotion = "🟡 紧张/急促"
    elif cps < FAST_SPEECH_CPS * 0.8: emotion = "🟢 放松/缓慢"
    else: emotion = "🟢 正常"
    
    has_bias, matched_dict = detect_bias_content(text)
    if has_bias:
        details = " | ".join([f"{k}: {','.join(v)}" for k, v in matched_dict.items()])
        interaction_state = f"⚠️ 存在偏见 ({details})"
    elif len(text) < 2: interaction_state = "🟡 内容不足"
    else: interaction_state = "✅ 正常交流"
    
    if volume > SHOUTING_THRESHOLD and has_bias: risk_level = "🔴 高风险"
    elif has_bias or volume > SHOUTING_THRESHOLD or cps > FAST_SPEECH_CPS * 1.5: risk_level = "🟡 中风险"
    else: risk_level = "🟢 低风险"
    
    return emotion, interaction_state, risk_level

def generate_ai_suggestion(facial_emotion: str, audio_emotion: str, speed: float, volume: int, interaction_state: str) -> str:
    if "存在偏见" in interaction_state: return "[特效:落叶冷场]"
    if speed > FAST_SPEECH_CPS * 1.2 or facial_emotion in ["sad", "fear"]: return "[特效:绿色森林]"
    if volume > 0 and volume < 20: return "[特效:绽放花朵]"
    return "[特效:安静倾听]"

# ==========================================
# 🎨 核心进化：物理粒子动效引擎 (Particle Engine)
# ==========================================
def render_virtual_audience_html(suggestion_text: str) -> str:
    """利用 Python 动态生成带有 CSS3 GPU 硬件加速的粒子动画系统"""
    
    # 定义前端 CSS3 物理引擎法则
    css = """
    <style>
    .particle-board { position: relative; width: 100%; height: 280px; overflow: hidden; border-radius: 16px; display: flex; flex-direction: column; align-items: center; justify-content: center; box-shadow: inset 0 0 40px rgba(0,0,0,0.6); transition: background-color 1.5s ease; }
    .particle { position: absolute; pointer-events: none; }
    
    /* 物理引擎 1：重力飘落 (冷场) */
    @keyframes fall { 0% { top: -15%; opacity: 1; } 100% { top: 110%; opacity: 0; } }
    @keyframes sway { 0%, 100% { transform: translateX(0px) rotate(0deg); } 50% { transform: translateX(40px) rotate(60deg); } }
    .leaf { font-size: 28px; animation: fall linear infinite, sway ease-in-out infinite; }

    /* 物理引擎 2：反重力上浮 (鼓励) */
    @keyframes floatUp { 0% { bottom: -10%; opacity: 0; transform: scale(0.5); } 20% { opacity: 1; } 100% { bottom: 110%; opacity: 0; transform: scale(1.5); } }
    .flower { font-size: 32px; animation: floatUp linear infinite; }

    /* 物理引擎 3：生命呼吸光斑 (舒缓) */
    @keyframes pulse { 0% { transform: scale(0.8); opacity: 0.2; } 50% { transform: scale(1.5); opacity: 0.8; box-shadow: 0 0 20px #4ade80; } 100% { transform: scale(0.8); opacity: 0.2; } }
    @keyframes wander { 0% { transform: translate(0, 0); } 50% { transform: translate(30px, -30px); } 100% { transform: translate(0, 0); } }
    .firefly { width: 12px; height: 12px; background: #4ade80; border-radius: 50%; animation: pulse 3s infinite, wander 5s ease-in-out infinite; }
    
    /* 文字排版 */
    .title-text { z-index: 10; font-size: 28px; font-weight: 800; text-shadow: 0 4px 6px rgba(0,0,0,0.8); margin-bottom: 10px; letter-spacing: 2px; }
    .sub-text { z-index: 10; font-size: 16px; color: rgba(255,255,255,0.8); text-shadow: 0 2px 4px rgba(0,0,0,0.8); }
    </style>
    """
    
    # 动态粒子发射器
    def emit_particles(ptype, count):
        html = ""
        for _ in range(count):
            left = random.randint(5, 95)
            delay = random.uniform(0, 3)
            if ptype == 'leaf':
                dur_fall, dur_sway = random.uniform(3, 6), random.uniform(2, 4)
                html += f"<div class='particle leaf' style='left:{left}%; animation-duration:{dur_fall}s, {dur_sway}s; animation-delay:{delay}s, {delay}s;'>🍂</div>"
            elif ptype == 'flower':
                dur = random.uniform(4, 7)
                html += f"<div class='particle flower' style='left:{left}%; animation-duration:{dur}s; animation-delay:{delay}s;'>🌸</div>"
            elif ptype == 'firefly':
                top = random.randint(10, 90)
                dur = random.uniform(3, 6)
                html += f"<div class='particle firefly' style='left:{left}%; top:{top}%; animation-duration:{dur}s, {dur+1}s; animation-delay:{delay}s;'></div>"
        return html

    # 根据导演指令加载不同的粒子系统和氛围灯光
    if "落叶冷场" in suggestion_text:
        bg_color, title_color = "#271c19", "#fca5a5"
        title, sub = "气氛降至冰点，观众陷入沉默", "检测到偏见表述，请尝试缓和气氛..."
        particles = emit_particles('leaf', 20)
    elif "绿色森林" in suggestion_text:
        bg_color, title_color = "#064e3b", "#86efac"
        title, sub = "观众察觉到你的紧张，送上一片森林", "深呼吸，跟随光斑的节奏放慢语速..."
        particles = emit_particles('firefly', 25)
    elif "绽放花朵" in suggestion_text:
        bg_color, title_color = "#4c1d95", "#f9a8d4"
        title, sub = "观众被你打动，送上漫天飞花", "讲得非常棒！请自信地大声表达"
        particles = emit_particles('flower', 15)
    else:
        bg_color, title_color = "#0f172a", "#cbd5e1"
        title, sub = "✨ 虚拟听众正在专注倾听 ✨", "节奏完美，请继续保持你的风采"
        particles = "" # 正常倾听时不加过度干扰

    return f"{css}<div class='particle-board' style='background-color: {bg_color};'>{particles}<div class='title-text' style='color:{title_color}'>{title}</div><div class='sub-text'>{sub}</div></div>"

# ==========================================
# 🎥 视频情绪识别线程
# ==========================================
def video_emotion_thread():
    global last_video_frame, face_cache
    try:
        video_model = YOLO(MODEL_PATH)
        video_model.to('cpu') 
        video_model.eval()
        FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    except Exception as e:
        print(f"❌ 视频模型初始化失败：{e}")
        return
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
    empty_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    emotion_colors = {"happy": (0, 255, 0), "neutral": (0, 255, 255), "surprise": (255, 0, 0), "sad": (0, 0, 255), "angry": (0, 0, 255), "fear": (0, 0, 255)}
    frame_counter = 0
    while IS_RUNNING:
        ret, frame = cap.read()
        if not ret: frame = empty_frame
        else:
            frame = cv2.flip(frame, 1)
            frame_counter += 1
            if frame_counter % 5 == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                if len(faces) > 0:
                    x, y, w, h = faces[0]
                    x1, y1 = max(0, x - 20), max(0, y - 20)
                    x2, y2 = min(320, x + w + 20), min(240, y + h + 20)
                    face_roi = frame[y1:y2, x1:x2]
                    if face_roi.size > 0:
                        results = video_model(face_roi, device='cpu', verbose=False, imgsz=224)
                        emotion = results[0].names[results[0].probs.top1]
                        confidence = results[0].probs.top1conf.item()
                        face_cache.update({"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1, "emotion": emotion, "confidence": confidence, "color": emotion_colors.get(emotion, (0, 255, 255))})
            if face_cache["w"] > 0 and face_cache["h"] > 0:
                cv2.rectangle(frame, (face_cache["x"], face_cache["y"]), (face_cache["x"] + face_cache["w"], face_cache["y"] + face_cache["h"]), face_cache["color"], 2)
                cv2.putText(frame, f"{face_cache['emotion']} ({face_cache['confidence']:.2f})", (face_cache["x"], max(10, face_cache["y"] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, face_cache["color"], 1)
        cv2.imshow("SOCI-AI Vision Radar (Press Q to close)", frame)
        cv2.waitKey(1)
        last_video_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    cv2.destroyAllWindows()

# ==========================================
# 🎙️ 音频分析线程
# ==========================================
def audio_analysis_thread():
    stop_sensing()
    time.sleep(0.1)
    try:
        for pure_text, tags, metrics, _, peak_volume, alert_msg in start_sensing():
            if not IS_RUNNING: break
            pure_text, metrics, peak_volume = pure_text or "", metrics or {"语速": "0.0字/秒", "音量": "0"}, peak_volume or 0
            emotion, interaction_state, risk_level = analyze_social_signals(pure_text, metrics, peak_volume)
            audio_result = {
                "text": pure_text, "speed": metrics["语速"], "volume": str(peak_volume),
                "emotion": emotion, "interaction": interaction_state, "risk": risk_level
            }
            if not audio_queue.empty():
                try: audio_queue.get_nowait()
                except queue.Empty: pass
            audio_queue.put(audio_result)
    except Exception as e: pass
    finally: stop_sensing()

# ==========================================
# 🔄 主生成器
# ==========================================
def sync_generator():
    global IS_RUNNING, last_video_frame, face_cache
    IS_RUNNING = True
    threading.Thread(target=video_emotion_thread, daemon=True).start()
    threading.Thread(target=audio_analysis_thread, daemon=True).start()
    
    default_audio = {"text": "", "speed": "0.0字/秒", "volume": "0", "emotion": "🟢 正常", "interaction": "✅ 正常交流", "risk": "🟢 低风险"}
    default_video = np.zeros((240, 320, 3), dtype=np.uint8)
    last_audio_result = default_audio
    update_interval = 0.5
    last_update_time = time.time()
    
    while IS_RUNNING:
        current_time = time.time()
        if current_time - last_update_time < update_interval:
            time.sleep(0.01)
            continue
        
        video_frame = last_video_frame if last_video_frame is not None else default_video
        try:
            audio_result = audio_queue.get_nowait()
            last_audio_result = audio_result
        except queue.Empty:
            audio_result = last_audio_result
        
        facial_emotion = face_cache["emotion"] if face_cache["emotion"] else "neutral"
        audio_emotion = audio_result["emotion"]
        try: speed = float(audio_result["speed"].replace("字/秒", ""))
        except: speed = 0.0
        try: volume = int(float(''.join([c for c in audio_result["volume"] if c.isdigit() or c == '.'])))
        except: volume = 0
        
        # 提取导演指令并渲染为高级粒子特效
        ai_suggestion = generate_ai_suggestion(facial_emotion, audio_emotion, speed, volume, audio_result["interaction"])
        html_effect = render_virtual_audience_html(ai_suggestion)
        
        yield (
            video_frame, audio_result["text"], audio_result["speed"], audio_result["volume"],
            audio_result["emotion"], audio_result["interaction"], audio_result["risk"], html_effect
        )
        last_update_time = current_time

def stop_all():
    global IS_RUNNING, last_video_frame, face_cache
    IS_RUNNING = False
    stop_sensing()
    cv2.destroyAllWindows()
    last_video_frame = None
    face_cache = {"x": 0, "y": 0, "w": 0, "h": 0, "emotion": "neutral", "confidence": 0.0, "color": (0, 255, 255)}
    default_html = render_virtual_audience_html("系统已停止")
    return (np.zeros((240, 320, 3), dtype=np.uint8), "", "0.0字/秒", "0", "🟢 正常", "✅ 正常交流", "🟢 低风险", default_html)

# ==========================================
# 🌐 终极前沿 HCI 界面设计
# ==========================================
def create_gradio_ui():
    with gr.Blocks(title="SOCI-AI 社交辅助系统", css="footer {visibility: hidden}") as demo:
        gr.Markdown("# 🎙️ SOCI-AI 社交辅助系统 (沉浸式动效干预版)")
        gr.Markdown("### 彻底摒弃传统弹窗警告，引入【实时物理粒子引擎】，利用环境渲染实现低认知负荷的情绪与社交干预。")
        
        # 视觉重心：粒子动效大屏
        gr.Markdown("## 🌌 沉浸式环境反馈区")
        audience_html = gr.HTML(render_virtual_audience_html(""), label="可视交互区")
        
        gr.Markdown("---")
        
        # 开发者监控底盘
        with gr.Row():
            with gr.Column(scale=1):
                video_out = gr.Image(label="Vision Radar (底层监控)", type="numpy", streaming=True)
            with gr.Column(scale=2):
                text_out = gr.Textbox(label="NLP 文本流", lines=2)
                with gr.Row():
                    speed_out = gr.Textbox(label="声学特征: 语速")
                    volume_out = gr.Textbox(label="声学特征: 音量")
                with gr.Row():
                    emotion_out = gr.Textbox(label="多模态情绪融合")
                    interaction_out = gr.Textbox(label="偏见/冒犯探针")
                risk_out = gr.Textbox(label="综合社交风险评级")
        
        with gr.Row():
            start_btn = gr.Button("▶️ 启动多模态引擎", variant="primary")
            stop_btn = gr.Button("🛑 终止运行")
        
        start_btn.click(
            fn=sync_generator,
            outputs=[video_out, text_out, speed_out, volume_out, emotion_out, interaction_out, risk_out, audience_html]
        )
        stop_btn.click(
            fn=stop_all,
            outputs=[video_out, text_out, speed_out, volume_out, emotion_out, interaction_out, risk_out, audience_html]
        )
    return demo

if __name__ == "__main__":
    def signal_handler(sig, frame):
        global IS_RUNNING
        IS_RUNNING = False
        stop_sensing()
        cv2.destroyAllWindows()
        print("\n✅ 程序已停止")
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        demo = create_gradio_ui()
        demo.queue().launch(server_name="127.0.0.1", server_port=7861, share=False, show_error=True)
    except Exception as e:
        IS_RUNNING = False
        stop_sensing()
        sys.exit(1)'''
import sys
import re
import signal
import cv2
import numpy as np
import threading
import queue
import time
import json
import random
from typing import Tuple, Dict
import gradio as gr
from ultralytics import YOLO
import os

# ==========================================
# 📦 音频模块导入
# ==========================================
try:
    from soci_funasr_V3 import (
        start_sensing, stop_sensing, 
        SHOUTING_THRESHOLD, FAST_SPEECH_CPS
    )
except ImportError as e:
    print(f"❌ 导入音频模块失败：{e}")
    sys.exit(1)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(os.path.join(
    CURRENT_DIR, "..", "..", 
    "video_project", "runs", "classify", "runs", "cls", "yolov8n_cls_train", "weights", "best.pt"
))

IS_RUNNING = False
audio_queue = queue.Queue(maxsize=1)
last_video_frame = None
face_cache = {"x": 0, "y": 0, "w": 0, "h": 0, "emotion": "neutral", "confidence": 0.0, "color": (0, 255, 255)}

# ==========================================
# 🚀 极速偏见探针 (JSON)
# ==========================================
def load_and_compile_lexicon(json_name="bias_lexicon.json"):
    full_path = os.path.join(CURRENT_DIR, json_name)
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            lexicon_dict = json.load(f)
    except FileNotFoundError:
        lexicon_dict = {"Gender": ["女拳", "女司机", "重男轻女"], "Region": ["地域黑", "外地佬", "偷井盖"]}
    
    compiled_patterns = {}
    for category, words in lexicon_dict.items():
        escaped_words = map(re.escape, words)
        compiled_patterns[category] = re.compile("|".join(escaped_words), re.IGNORECASE)
    return compiled_patterns

COMPILED_BIAS_PATTERNS = load_and_compile_lexicon()

def detect_bias_content(text: str) -> Tuple[bool, Dict[str, list]]:
    if not text: return False, {}
    matched_results = {}
    has_bias = False
    for category, pattern in COMPILED_BIAS_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            has_bias = True
            matched_results[category] = list(set(matches))
    return has_bias, matched_results

# ==========================================
# 🧠 HCI 社交信号分析
# ==========================================
def analyze_social_signals(text: str, metrics: Dict[str, str], peak_volume: int) -> Tuple[str, str, str]:
    try: cps = float(metrics["语速"].replace("字/秒", "") if isinstance(metrics["语速"], str) else metrics["语速"])
    except: cps = 0.0
    try: volume = int(peak_volume)
    except: volume = 0
    
    if volume > SHOUTING_THRESHOLD: emotion = "🔴 愤怒/激动"
    elif cps > FAST_SPEECH_CPS * 1.2: emotion = "🟡 紧张/急促"
    elif cps < FAST_SPEECH_CPS * 0.8: emotion = "🟢 放松/缓慢"
    else: emotion = "🟢 正常"
    
    has_bias, matched_dict = detect_bias_content(text)
    if has_bias:
        details = " | ".join([f"{k}: {','.join(v)}" for k, v in matched_dict.items()])
        interaction_state = f"⚠️ 存在偏见 ({details})"
    elif len(text) < 2: interaction_state = "🟡 内容不足"
    else: interaction_state = "✅ 正常交流"
    
    if volume > SHOUTING_THRESHOLD and has_bias: risk_level = "🔴 高风险"
    elif has_bias or volume > SHOUTING_THRESHOLD or cps > FAST_SPEECH_CPS * 1.5: risk_level = "🟡 中风险"
    else: risk_level = "🟢 低风险"
    
    return emotion, interaction_state, risk_level

def generate_ai_suggestion(facial_emotion: str, audio_emotion: str, speed: float, volume: int, interaction_state: str) -> str:
    if "存在偏见" in interaction_state: return "[特效:落叶冷场]"
    if speed > FAST_SPEECH_CPS * 1.2 or facial_emotion in ["sad", "fear"]: return "[特效:绿色森林]"
    if volume > 0 and volume < 20: return "[特效:绽放花朵]"
    return "[特效:安静倾听]"

# ==========================================
# 🎨 物理粒子动效引擎
# ==========================================
def render_virtual_audience_html(suggestion_text: str) -> str:
    css = """
    <style>
    .particle-board { position: relative; width: 100%; height: 280px; overflow: hidden; border-radius: 16px; display: flex; flex-direction: column; align-items: center; justify-content: center; box-shadow: inset 0 0 40px rgba(0,0,0,0.6); transition: background-color 1.5s ease; }
    .particle { position: absolute; pointer-events: none; }
    @keyframes fall { 0% { top: -15%; opacity: 1; } 100% { top: 110%; opacity: 0; } }
    @keyframes sway { 0%, 100% { transform: translateX(0px) rotate(0deg); } 50% { transform: translateX(40px) rotate(60deg); } }
    .leaf { font-size: 28px; animation: fall linear infinite, sway ease-in-out infinite; }
    @keyframes floatUp { 0% { bottom: -10%; opacity: 0; transform: scale(0.5); } 20% { opacity: 1; } 100% { bottom: 110%; opacity: 0; transform: scale(1.5); } }
    .flower { font-size: 32px; animation: floatUp linear infinite; }
    @keyframes pulse { 0% { transform: scale(0.8); opacity: 0.2; } 50% { transform: scale(1.5); opacity: 0.8; box-shadow: 0 0 20px #4ade80; } 100% { transform: scale(0.8); opacity: 0.2; } }
    @keyframes wander { 0% { transform: translate(0, 0); } 50% { transform: translate(30px, -30px); } 100% { transform: translate(0, 0); } }
    .firefly { width: 12px; height: 12px; background: #4ade80; border-radius: 50%; animation: pulse 3s infinite, wander 5s ease-in-out infinite; }
    .title-text { z-index: 10; font-size: 28px; font-weight: 800; text-shadow: 0 4px 6px rgba(0,0,0,0.8); margin-bottom: 10px; letter-spacing: 2px; }
    .sub-text { z-index: 10; font-size: 16px; color: rgba(255,255,255,0.8); text-shadow: 0 2px 4px rgba(0,0,0,0.8); }
    </style>
    """
    def emit_particles(ptype, count):
        html = ""
        for _ in range(count):
            left = random.randint(5, 95)
            delay = random.uniform(0, 3)
            if ptype == 'leaf':
                dur_fall, dur_sway = random.uniform(3, 6), random.uniform(2, 4)
                html += f"<div class='particle leaf' style='left:{left}%; animation-duration:{dur_fall}s, {dur_sway}s; animation-delay:{delay}s, {delay}s;'>🍂</div>"
            elif ptype == 'flower':
                dur = random.uniform(4, 7)
                html += f"<div class='particle flower' style='left:{left}%; animation-duration:{dur}s; animation-delay:{delay}s;'>🌸</div>"
            elif ptype == 'firefly':
                top = random.randint(10, 90)
                dur = random.uniform(3, 6)
                html += f"<div class='particle firefly' style='left:{left}%; top:{top}%; animation-duration:{dur}s, {dur+1}s; animation-delay:{delay}s;'></div>"
        return html

    if "落叶冷场" in suggestion_text:
        bg_color, title_color = "#271c19", "#fca5a5"
        title, sub = "气氛降至冰点，观众陷入沉默", "检测到偏见表述，请尝试缓和气氛..."
        particles = emit_particles('leaf', 20)
    elif "绿色森林" in suggestion_text:
        bg_color, title_color = "#064e3b", "#86efac"
        title, sub = "观众察觉到你的紧张，送上一片森林", "深呼吸，跟随光斑的节奏放慢语速..."
        particles = emit_particles('firefly', 25)
    elif "绽放花朵" in suggestion_text:
        bg_color, title_color = "#4c1d95", "#f9a8d4"
        title, sub = "观众被你打动，送上漫天飞花", "讲得非常棒！请自信地大声表达"
        particles = emit_particles('flower', 15)
    else:
        bg_color, title_color = "#0f172a", "#cbd5e1"
        title, sub = "✨ 虚拟听众正在专注倾听 ✨", "节奏完美，请继续保持你的风采"
        particles = "" 

    return f"{css}<div class='particle-board' style='background-color: {bg_color};'>{particles}<div class='title-text' style='color:{title_color}'>{title}</div><div class='sub-text'>{sub}</div></div>"

# ==========================================
# 🎥 视频情绪识别线程
# ==========================================
def video_emotion_thread():
    global last_video_frame, face_cache
    try:
        video_model = YOLO(MODEL_PATH)
        video_model.to('cpu') 
        video_model.eval()
        FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    except Exception as e: return
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
    empty_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    emotion_colors = {"happy": (0, 255, 0), "neutral": (0, 255, 255), "surprise": (255, 0, 0), "sad": (0, 0, 255), "angry": (0, 0, 255), "fear": (0, 0, 255)}
    frame_counter = 0
    while IS_RUNNING:
        ret, frame = cap.read()
        if not ret: frame = empty_frame
        else:
            frame = cv2.flip(frame, 1)
            frame_counter += 1
            if frame_counter % 5 == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                if len(faces) > 0:
                    x, y, w, h = faces[0]
                    x1, y1 = max(0, x - 20), max(0, y - 20)
                    x2, y2 = min(320, x + w + 20), min(240, y + h + 20)
                    face_roi = frame[y1:y2, x1:x2]
                    if face_roi.size > 0:
                        results = video_model(face_roi, device='cpu', verbose=False, imgsz=224)
                        emotion = results[0].names[results[0].probs.top1]
                        confidence = results[0].probs.top1conf.item()
                        face_cache.update({"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1, "emotion": emotion, "confidence": confidence, "color": emotion_colors.get(emotion, (0, 255, 255))})
            if face_cache["w"] > 0 and face_cache["h"] > 0:
                cv2.rectangle(frame, (face_cache["x"], face_cache["y"]), (face_cache["x"] + face_cache["w"], face_cache["y"] + face_cache["h"]), face_cache["color"], 2)
                cv2.putText(frame, f"{face_cache['emotion']} ({face_cache['confidence']:.2f})", (face_cache["x"], max(10, face_cache["y"] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, face_cache["color"], 1)
        cv2.imshow("SOCI-AI Vision Radar (Press Q to close)", frame)
        cv2.waitKey(1)
        last_video_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    cv2.destroyAllWindows()

# ==========================================
# 🎙️ 音频分析线程
# ==========================================
def audio_analysis_thread():
    stop_sensing()
    time.sleep(0.1)
    try:
        for pure_text, tags, metrics, _, peak_volume, alert_msg in start_sensing():
            if not IS_RUNNING: break
            pure_text, metrics, peak_volume = pure_text or "", metrics or {"语速": "0.0字/秒", "音量": "0"}, peak_volume or 0
            emotion, interaction_state, risk_level = analyze_social_signals(pure_text, metrics, peak_volume)
            audio_result = {
                "text": pure_text, "speed": metrics["语速"], "volume": str(peak_volume),
                "emotion": emotion, "interaction": interaction_state, "risk": risk_level
            }
            if not audio_queue.empty():
                try: audio_queue.get_nowait()
                except queue.Empty: pass
            audio_queue.put(audio_result)
    except Exception as e: pass
    finally: stop_sensing()

# ==========================================
# 🛠️ 开发者静音文本注入器
# ==========================================
def inject_debug_text(test_text):
    """即使不说话，也能将输入的文字直接压入分析队列，用于静音测试特效"""
    if not test_text or not IS_RUNNING: return ""
    
    # 模拟标准的语音分析流水线（假设语速正常，音量正常）
    emotion, interaction_state, risk_level = analyze_social_signals(test_text, {"语速": "5.0字/秒"}, 100)
    audio_result = {
        "text": test_text, "speed": "5.0字/秒", "volume": "100",
        "emotion": emotion, "interaction": interaction_state, "risk": risk_level
    }
    
    # 强行覆盖当前的音频结果
    if not audio_queue.empty():
        try: audio_queue.get_nowait()
        except queue.Empty: pass
    audio_queue.put(audio_result)
    
    return "" # 返回空字符串以清空输入框

# ==========================================
# 🔄 主生成器
# ==========================================
def sync_generator():
    global IS_RUNNING, last_video_frame, face_cache
    IS_RUNNING = True
    threading.Thread(target=video_emotion_thread, daemon=True).start()
    threading.Thread(target=audio_analysis_thread, daemon=True).start()
    
    default_video = np.zeros((240, 320, 3), dtype=np.uint8)
    last_audio_result = {"text": "", "speed": "0.0字/秒", "volume": "0", "emotion": "🟢 正常", "interaction": "✅ 正常交流", "risk": "🟢 低风险"}
    last_update_time = time.time()
    
    while IS_RUNNING:
        current_time = time.time()
        if current_time - last_update_time < 0.5:
            time.sleep(0.01)
            continue
        
        video_frame = last_video_frame if last_video_frame is not None else default_video
        try:
            audio_result = audio_queue.get_nowait()
            last_audio_result = audio_result
        except queue.Empty:
            audio_result = last_audio_result
        
        facial_emotion = face_cache["emotion"] if face_cache["emotion"] else "neutral"
        try: speed = float(audio_result["speed"].replace("字/秒", ""))
        except: speed = 0.0
        try: volume = int(float(''.join([c for c in audio_result["volume"] if c.isdigit() or c == '.'])))
        except: volume = 0
        
        ai_suggestion = generate_ai_suggestion(facial_emotion, audio_result["emotion"], speed, volume, audio_result["interaction"])
        html_effect = render_virtual_audience_html(ai_suggestion)
        
        yield (
            video_frame, audio_result["text"], audio_result["speed"], audio_result["volume"],
            audio_result["emotion"], audio_result["interaction"], audio_result["risk"], html_effect
        )
        last_update_time = current_time

def stop_all():
    global IS_RUNNING, last_video_frame, face_cache
    IS_RUNNING = False
    stop_sensing()
    cv2.destroyAllWindows()
    last_video_frame = None
    face_cache = {"x": 0, "y": 0, "w": 0, "h": 0, "emotion": "neutral", "confidence": 0.0, "color": (0, 255, 255)}
    default_html = render_virtual_audience_html("系统已停止")
    return (np.zeros((240, 320, 3), dtype=np.uint8), "", "0.0字/秒", "0", "🟢 正常", "✅ 正常交流", "🟢 低风险", default_html)

# ==========================================
# 🌐 终极前沿 HCI 界面设计
# ==========================================
def create_gradio_ui():
    with gr.Blocks(title="SOCI-AI 社交辅助系统", css="footer {visibility: hidden}") as demo:
        gr.Markdown("# 🎙️ SOCI-AI 社交辅助系统 (沉浸式动效干预版)")
        
        # 【新增】静音调试模块
        with gr.Accordion("🛠️ 开发者静音测试台 (点击展开)", open=False):
            gr.Markdown("不方便说话时，请先点击下方的『▶️启动』，然后在此框内输入测试词汇并 **按回车**，即可直接触发特效！")
            debug_input = gr.Textbox(label="输入测试文本", placeholder="例如：女司机 / 外地佬...")
        
        gr.Markdown("## 🌌 沉浸式环境反馈区")
        audience_html = gr.HTML(render_virtual_audience_html(""), label="可视交互区")
        gr.Markdown("---")
        
        with gr.Row():
            with gr.Column(scale=1):
                video_out = gr.Image(label="Vision Radar", type="numpy", streaming=True)
            with gr.Column(scale=2):
                text_out = gr.Textbox(label="NLP 文本流", lines=2)
                with gr.Row():
                    speed_out = gr.Textbox(label="声学特征: 语速")
                    volume_out = gr.Textbox(label="声学特征: 音量")
                with gr.Row():
                    emotion_out = gr.Textbox(label="多模态情绪融合")
                    interaction_out = gr.Textbox(label="偏见/冒犯探针")
                risk_out = gr.Textbox(label="综合社交风险评级")
        
        with gr.Row():
            start_btn = gr.Button("▶️ 启动多模态引擎", variant="primary")
            stop_btn = gr.Button("🛑 终止运行")
        
        # 绑定核心事件
        start_btn.click(fn=sync_generator, outputs=[video_out, text_out, speed_out, volume_out, emotion_out, interaction_out, risk_out, audience_html])
        stop_btn.click(fn=stop_all, outputs=[video_out, text_out, speed_out, volume_out, emotion_out, interaction_out, risk_out, audience_html])
        
        # 【新增】绑定调试台事件
        debug_input.submit(fn=inject_debug_text, inputs=[debug_input], outputs=[debug_input])
        
    return demo

if __name__ == "__main__":
    def signal_handler(sig, frame):
        global IS_RUNNING
        IS_RUNNING = False
        stop_sensing()
        cv2.destroyAllWindows()
        print("\n✅ 程序已停止")
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        demo = create_gradio_ui()
        demo.queue().launch(server_name="127.0.0.1", server_port=7861, share=False, show_error=True)
    except Exception as e:
        IS_RUNNING = False
        stop_sensing()
        sys.exit(1)