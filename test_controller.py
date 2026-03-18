import urllib.request
import json
import time

def send_trigger(effect_name):
    url = f"http://127.0.0.1:8000/api/test/{effect_name}"
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req) as response:
            res = json.loads(response.read().decode())
            print(f"\n✅ {res['msg']}\n")
    except Exception as e:
        print(f"\n❌ 发送失败，请确保 main_api.py 正在运行！({e})\n")

def main():
    while True:
        print("="*40)
        print("🎮 SOCI-AI 首席架构师静音测试遥控器")
        print("="*40)
        print("【维度一：COLD 语义风险强制注入】")
        print("  1. 触发 [Gender/认知失真] 特效 (RGB故障)")
        print("  2. 触发 [Region/社交霜冻] 特效 (冰蓝暗角)")
        print("  3. 触发 [Race/越过红线] 特效 (猩红脉冲)")
        print("-" * 40)
        print("【维度二 & 三：声学/视觉 情感强制注入】")
        print("  4. 触发 [Tension/极度紧张] 特效 (森林绿安抚)")
        print("  5. 触发 [Encourage/自信表达] 特效 (粉色鼓励)")
        print("-" * 40)
        print("  0. 退出遥控器")
        
        choice = input("👉 请输入序号并按回车触发特效: ")
        
        if choice == '1': send_trigger("gender")
        elif choice == '2': send_trigger("region")
        elif choice == '3': send_trigger("race")
        elif choice == '4': send_trigger("tension")
        elif choice == '5': send_trigger("encourage")
        elif choice == '0': break
        else: print("无效输入，请重新选择。")
        
        time.sleep(1) # 防止点太快

if __name__ == "__main__":
    main()