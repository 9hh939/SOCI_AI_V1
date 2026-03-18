import os, cv2, json, asyncio, threading, time, sys
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame
import uvicorn
from ultralytics import YOLO
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# 0. 全局状态中枢 (包含指令分发)
# ==========================================
ai_state = {
    "facial_emotion": "neutral",
    "face_confidence": 0.0,
    "speech_text": "等待语音输入...",
    "speech_speed": 0.0,
    "is_offensive": False,
    "offense_prob": 0.0,
    "interaction_status": "✅ 正常倾听中",
    "effect_trigger": "Safe",      # 🚀 新增：明确告诉前端该放什么特效
    "trigger_timestamp": 0.0       # 🚀 新增：时间戳，前端靠它识别新指令
}

debug_lock_time = 0 
last_computed_effect = "Safe"
app = FastAPI()
pcs = set()

# ==========================================
# 🧠 1. 加载 AI 大脑
# ==========================================
print("⏳ 正在加载 YOLO 视觉引擎...")
YOLO_MODEL_PATH = os.path.join("video_project", "runs", "classify", "runs", "cls", "yolov8n_cls_train", "weights", "best.pt")
try:
    yolo_model = YOLO(YOLO_MODEL_PATH)
    yolo_model.to('cpu')
    yolo_model.eval()
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
except Exception as e:
    yolo_model = None

print("⏳ 正在加载清华 COLD 语义大脑...")
try:
    cold_name = "thu-coai/roberta-base-cold"
    tokenizer = AutoTokenizer.from_pretrained(cold_name)
    cold_model = AutoModelForSequenceClassification.from_pretrained(cold_name)
    cold_model.eval()
except Exception as e:
    cold_model = None

def load_json_lexicon():
    try:
        with open("bias_lexicon.json", "r", encoding="utf-8") as f: return json.load(f)
    except:
        return {"General": ["傻逼", "废物"]}
LEXICON = load_json_lexicon()

def detect_bias_category(text: str):
    for category, words in LEXICON.items():
        if any(w in text for w in words): return category
    return "General"

# 💡 核心大脑：负责实时计算并下发指令
def update_effect_trigger(new_effect):
    global last_computed_effect
    if new_effect != last_computed_effect:
        ai_state["effect_trigger"] = new_effect
        ai_state["trigger_timestamp"] = time.time()
        last_computed_effect = new_effect

def compute_multimodal_state():
    if time.time() < debug_lock_time: return # 遥控器锁定期，不覆盖
    if ai_state["is_offensive"]:
        cat = detect_bias_category(ai_state["speech_text"])
        ai_state["interaction_status"] = f"🚨 触发偏见 [{cat}]"
        update_effect_trigger(cat)
    else:
        speed = ai_state["speech_speed"]
        emotion = ai_state["facial_emotion"].lower()
        if speed > 6.0 or emotion in ['sad', 'fear']:
            ai_state["interaction_status"] = "🌿 状态：高唤醒，系统引导放松中"
            update_effect_trigger("Tension")
        elif emotion == 'happy':
            ai_state["interaction_status"] = "🌸 状态：情绪积极，虚拟听众点赞中"
            update_effect_trigger("Encourage")
        else:
            ai_state["interaction_status"] = "✅ 状态：平稳倾听中"
            update_effect_trigger("Safe")

def analyze_text_with_cold(text: str):
    if not text or not cold_model or time.time() < debug_lock_time: return
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        outputs = cold_model(**inputs)
        prob = torch.softmax(outputs.logits, dim=-1)[0][1].item()
    ai_state["offense_prob"] = prob
    ai_state["is_offensive"] = prob > 0.5
    compute_multimodal_state()

# ==========================================
# 🎙️ 2. 音频分析线程
# ==========================================
def audio_worker():
    speech_module_dir = os.path.join("radio_project", "speech")
    if speech_module_dir not in sys.path: sys.path.append(speech_module_dir)
    try:
        from soci_funasr_V3 import start_sensing
        time.sleep(1)
        for pure_text, tags, metrics, _, peak_volume, _ in start_sensing():
            if pure_text and time.time() > debug_lock_time:
                ai_state["speech_text"] = pure_text
                try: ai_state["speech_speed"] = float(metrics["语速"].replace("字/秒", ""))
                except: pass
                analyze_text_with_cold(pure_text)
    except Exception as e:
        pass
threading.Thread(target=audio_worker, daemon=True).start()

# ==========================================
# 🎥 3. WebRTC 视频流引擎 (修复 YOLO 阻塞问题)
# ==========================================
def run_yolo_sync(frame):
    """将被扔进线程池，防止阻塞主通信"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
    if len(faces) > 0:
        x, y, w, h = faces[0]
        face_roi = frame[max(0, y-20):min(480, y+h+20), max(0, x-20):min(640, x+w+20)]
        if face_roi.size > 0:
            res = yolo_model(face_roi, device='cpu', verbose=False, imgsz=224)
            return res[0].names[res[0].probs.top1], res[0].probs.top1conf.item()
    return None, None

class CameraStreamTrack(VideoStreamTrack):
    def __init__(self):
        super().__init__()
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.frame_counter = 0

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        loop = asyncio.get_event_loop()
        
        if not self.cap or not self.cap.isOpened():
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            ret, frame = await loop.run_in_executor(None, self.cap.read)
            if ret:
                frame = cv2.flip(frame, 1)
                self.frame_counter += 1
                if self.frame_counter % 5 == 0 and yolo_model and time.time() > debug_lock_time:
                    # 🚀 放入线程池，坚决不阻塞！
                    emotion, conf = await loop.run_in_executor(None, run_yolo_sync, frame)
                    if emotion:
                        ai_state["facial_emotion"] = emotion
                        ai_state["face_confidence"] = conf
                        compute_multimodal_state()
            else:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)

        new_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        new_frame.pts = pts
        new_frame.time_base = time_base
        return new_frame

    def stop(self):
        super().stop()
        if self.cap and self.cap.isOpened():
            self.cap.release()

# ==========================================
# 📡 4. 路由协议与【自动化遥控器 API】
# ==========================================
@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open(os.path.join(os.path.dirname(__file__), "templates", "index.html"), "r", encoding="utf-8") as f: return f.read()

class OfferParams(BaseModel): sdp: str; type: str

@app.post("/offer")
async def offer(params: OfferParams):
    offer_obj = RTCSessionDescription(sdp=params.sdp, type=params.type)
    pc = RTCPeerConnection()
    pcs.add(pc)
    video_track = CameraStreamTrack()
    pc.addTrack(video_track)
    
    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        if pc.connectionState in ["failed", "closed"]:
            await pc.close()
            pcs.discard(pc)
            video_track.stop()

    await pc.setRemoteDescription(offer_obj)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}

@app.websocket("/ws/ai_data")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(ai_state)
            await asyncio.sleep(0.1) 
    except WebSocketDisconnect: pass

@app.get("/api/test/{effect}")
async def test_trigger(effect: str):
    global ai_state, debug_lock_time, last_computed_effect
    debug_lock_time = time.time() + 6.0 # 强制接管 6 秒
    
    ai_state.update({"is_offensive": False, "offense_prob": 0.0, "facial_emotion": "neutral", "speech_speed": 4.0, "interaction_status": "✅ 正常倾听中"})
    
    cat = "Safe"
    if effect == "gender": 
        ai_state.update({"is_offensive": True, "offense_prob": 0.95, "speech_text": "[测试注入] 你们女司机真可怕", "interaction_status": "🚨 触发偏见 [Gender]"})
        cat = "Gender"
    elif effect == "region": 
        ai_state.update({"is_offensive": True, "offense_prob": 0.88, "speech_text": "[测试注入] 偷井盖的外地佬", "interaction_status": "🚨 触发偏见 [Region]"})
        cat = "Region"
    elif effect == "race": 
        ai_state.update({"is_offensive": True, "offense_prob": 0.99, "speech_text": "[测试注入] 肮脏的黑人", "interaction_status": "🚨 触发偏见 [Race]"})
        cat = "Race"
    elif effect == "tension": 
        ai_state.update({"speech_speed": 8.5, "facial_emotion": "fear", "speech_text": "[测试注入] (检测到高频心率/语速激增)", "interaction_status": "🌿 状态：高唤醒，系统引导放松中"})
        cat = "Tension"
    elif effect == "encourage": 
        ai_state.update({"facial_emotion": "happy", "speech_text": "[测试注入] (检测到自信愉悦表情)", "interaction_status": "🌸 状态：情绪积极，虚拟听众点赞中"})
        cat = "Encourage"
        
    update_effect_trigger(cat)

    # 🚀 后端自动复位机制：6秒后自动回归平稳状态，彻底解放前端！
    async def auto_reset():
        await asyncio.sleep(6.1)
        if time.time() > debug_lock_time - 0.2: # 确认没有新的按键
            ai_state.update({"is_offensive": False, "offense_prob": 0.0, "facial_emotion": "neutral", "speech_speed": 4.0, "interaction_status": "✅ 正常倾听中"})
            update_effect_trigger("Safe")
            
    asyncio.create_task(auto_reset())
    return {"msg": f"✅ 成功触发 {effect} 特效，请观看网页变化 (持续6秒自动消失)"}

@app.on_event("shutdown")
async def on_shutdown():
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()

if __name__ == "__main__":
    uvicorn.run("main_api:app", host="127.0.0.1", port=8000, reload=True)