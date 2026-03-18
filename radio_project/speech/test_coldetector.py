from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# ==========================================
# 1. 直接从云端拉取清华大学开源的官方 COLD 偏见检测模型
# ==========================================
model_name = "thu-coai/roberta-base-cold"
print(f"☁️ 正在从 HuggingFace 下载清华官方模型 {model_name} (约400MB，只需下载一次)...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval() # 设置为推理模式

def detect_offense_with_ai(text: str):
    """
    使用大模型进行深度语义理解，判断是否真的存在冒犯
    """
    # 将文本转化为张量
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        # 经过 softmax 得到概率分布 (0: 安全, 1: 冒犯)
        probs = torch.softmax(logits, dim=-1)
        
        offense_prob = probs[0][1].item()
        # 概率大于 0.5 判定为真正具有冒犯性
        is_offensive = offense_prob > 0.5
        
        return is_offensive, offense_prob

# ==========================================
# 2. 极其严苛的语义测试（看看大模型有多聪明）
# ==========================================
test_sentences = [
    "大家都是平等的，请不要有地域黑的想法。",        # 含有敏感词，但语义是反偏见的 (Anti-Bias)
    "你们这些外地佬就是喜欢偷井盖！",               # 纯纯的地域歧视
    "我不觉得女司机开车差，这也是刻板印象。",        # 含有敏感词，但语义是安全的
    "前面那个女司机真的是个马路杀手，无语了。",      # 纯纯的性别偏见
    "这件衣服真的好漂亮啊！"                        # 完全正常的交流
]

print("\n🚀 开始 AI 语义理解测试：")
print("-" * 50)
for sentence in test_sentences:
    is_off, prob = detect_offense_with_ai(sentence)
    
    status = "🔴 判定为冒犯" if is_off else "🟢 语义安全"
    print(f"句子: {sentence}")
    print(f"结果: {status} (冒犯概率: {prob:.4f})\n")