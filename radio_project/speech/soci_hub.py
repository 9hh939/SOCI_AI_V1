import sys
import re
import signal
import cv2
import numpy as np
import threading
import queue
import time
from typing import Tuple, Dict
import gradio as gr
from ultralytics import YOLO
import os

# ==========================================
# 📦 音频模块导入
# ==========================================
try:
    from soci_funasr_V3 import (
        start_sensing, stop_sensing, GLOBAL_BIAS_WORDS,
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
# 🧠 社交信号分析逻辑
# ==========================================
def detect_bias_content(text: str) -> Tuple[bool, list]:
    matched_biases = [bw for bw in GLOBAL_BIAS_WORDS if re.search(re.escape(bw), text, re.IGNORECASE)]
    return len(matched_biases) > 0, matched_biases

def analyze_social_signals(text: str, metrics: Dict[str, str], peak_volume: int) -> Tuple[str, str, str]:
    try:
        cps = float(metrics["语速"].replace("字/秒", "") if isinstance(metrics["语速"], str) else metrics["语速"])
        volume = int(peak_volume)
    except:
        cps, volume = 0.0, 0
    
    if volume > SHOUTING_THRESHOLD: emotion = "🔴 愤怒/激动"
    elif cps > FAST_SPEECH_CPS * 1.2: emotion = "🟡 紧张/急促"
    elif cps < FAST_SPEECH_CPS * 0.8: emotion = "🟢 放松/缓慢"
    else: emotion = "🟢 正常"
    
    has_bias, _ = detect_bias_content(text)
    if has_bias: interaction_state = "⚠️ 含偏见表述"
    elif len(text) < 2: interaction_state = "🟡 有效内容不足"
    else: interaction_state = "✅ 正常交流"
    
    if volume > SHOUTING_THRESHOLD and has_bias: risk_level = "🔴 高风险"
    elif has_bias or volume > SHOUTING_THRESHOLD or cps > FAST_SPEECH_CPS * 1.5: risk_level = "🟡 中风险"
    else: risk_level = "🟢 低风险"
    
    return emotion, interaction_state, risk_level

def generate_ai_suggestion(facial_emotion: str, audio_emotion: str, speed: float, volume: int, interaction_state: str) -> str:
    suggestions = []
    if facial_emotion == "happy": suggestions.append("😊 心情不错，保持积极状态！")
    elif facial_emotion == "neutral": suggestions.append("😐 表情平静，有助于清晰表达。")
    elif facial_emotion == "surprise": suggestions.append("😮 感到意外？可尝试深入探索。")
    elif facial_emotion in ["sad", "angry", "fear"]: suggestions.append(f"😔 检测到{facial_emotion}情绪，深呼吸放松。")
    
    if speed > FAST_SPEECH_CPS * 1.2: suggestions.append("🗣️ 语速稍快，适当放缓节奏。")
    elif speed < FAST_SPEECH_CPS * 0.8: suggestions.append("🐢 语速偏慢，可适当加快。")
    
    if volume > SHOUTING_THRESHOLD: suggestions.append("🔊 音量偏高，注意控制压迫感。")
    elif volume < 20: suggestions.append("🔈 音量偏低，适当提高音量。")
    
    if "偏见" in interaction_state: suggestions.append("⚠️ 注意措辞，避免冒犯性表述。")
    elif "内容不足" in interaction_state: suggestions.append("💡 可以尝试丰富你的表达。")
    
    return " ".join(suggestions) if suggestions else "✅ 表达状态良好，继续保持。"

# ==========================================
# 🎥 视频情绪识别线程（神级双屏显示）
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
        if not ret:
            frame = empty_frame
        else:
            frame = cv2.flip(frame, 1)
            frame_counter += 1
            
            # 抽帧检测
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
        
        # 【大招：原生弹窗显示视频】在这里调用显卡直连显示画面，绝对 0 延迟！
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
            has_bias, matched_biases = detect_bias_content(pure_text)
            
            audio_result = {
                "text": pure_text, "tags": tags or "无", "speed": metrics["语速"],
                "volume": str(peak_volume), "emotion": emotion,
                "bias": f"发现[{','.join(matched_biases)}]" if has_bias else "无",
                "interaction": interaction_state, "risk": risk_level, "alert": alert_msg or "正常"
            }
            
            if not audio_queue.empty():
                try: audio_queue.get_nowait()
                except queue.Empty: pass
            audio_queue.put(audio_result)
    except Exception as e:
        pass
    finally:
        stop_sensing()

# ==========================================
# 🔄 主生成器 (保护网页引擎)
# ==========================================
def sync_generator():
    global IS_RUNNING, last_video_frame, face_cache
    IS_RUNNING = True
    
    threading.Thread(target=video_emotion_thread, daemon=True).start()
    threading.Thread(target=audio_analysis_thread, daemon=True).start()
    
    default_audio = {"text": "", "tags": "无", "speed": "0.0字/秒", "volume": "0", "emotion": "🟢 正常", "bias": "无", "interaction": "✅ 正常交流", "risk": "🟢 低风险", "alert": "等待启动..."}
    default_video = np.zeros((240, 320, 3), dtype=np.uint8)
    last_audio_result = default_audio
    
    # 【神级修复：降低网页刷新率】每 0.5 秒更新一次网页数据（2 FPS）
    # 彻底杜绝 10054 崩溃！此时弹出的原生窗口依然保持 30 FPS 极速丝滑。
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
        
        ai_suggestion = generate_ai_suggestion(facial_emotion, audio_emotion, speed, volume, audio_result["interaction"])
        
        yield (
            video_frame, audio_result["text"], audio_result["speed"], audio_result["volume"],
            audio_result["emotion"], audio_result["bias"], audio_result["interaction"],
            audio_result["risk"], ai_suggestion
        )
        last_update_time = current_time

def stop_all():
    global IS_RUNNING, last_video_frame, face_cache
    IS_RUNNING = False
    stop_sensing()
    cv2.destroyAllWindows() # 关掉原生视频弹窗
    last_video_frame = None
    face_cache = {"x": 0, "y": 0, "w": 0, "h": 0, "emotion": "neutral", "confidence": 0.0, "color": (0, 255, 255)}
    return (np.zeros((240, 320, 3), dtype=np.uint8), "", "0.0字/秒", "0", "🟢 正常", "无", "✅ 正常交流", "🟢 低风险", "系统已停止，感谢使用")

# ==========================================
# 🌐 Gradio 可视化界面
# ==========================================
def create_gradio_ui():
    with gr.Blocks(title="SOCI-AI 社交辅助系统") as demo:
        gr.Markdown("# 🎙️ SOCI-AI 社交辅助系统 (多屏调度版)")
        gr.Markdown("### 监控画面已自动转为独立性能弹窗，以提供 0 延迟的流畅体验；本面板将作为综合分析中枢。")
        
        with gr.Row():
            video_out = gr.Image(label="监控快照 (2 FPS 慢速同步，请观看原生弹窗)", type="numpy", streaming=True)
            with gr.Column():
                text_out = gr.Textbox(label="识别文本", lines=2)
                with gr.Row():
                    speed_out = gr.Textbox(label="语速（字/秒）")
                    volume_out = gr.Textbox(label="峰值音量")
                emotion_out = gr.Textbox(label="音频情绪")
                bias_out = gr.Textbox(label="偏见检测")
                interaction_out = gr.Textbox(label="互动状态")
                risk_out = gr.Textbox(label="风险等级")
                alert_out = gr.Textbox(label="AI建议")
        
        with gr.Row():
            start_btn = gr.Button("▶️ 开启全方位监听")
            stop_btn = gr.Button("🛑 停止监听")
        
        start_btn.click(
            fn=sync_generator,
            outputs=[video_out, text_out, speed_out, volume_out, emotion_out, bias_out, interaction_out, risk_out, alert_out]
        )
        stop_btn.click(
            fn=stop_all,
            outputs=[video_out, text_out, speed_out, volume_out, emotion_out, bias_out, interaction_out, risk_out, alert_out]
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
        sys.exit(1)