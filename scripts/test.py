import matplotlib.pyplot as plt
import numpy as np

# ========== Figure 1: modality comparison ==========
# ========== Figure 1: modality comparison ==========
labels = [
    "Audio", "MotionDynamics", "BallEvent",
    "Audio+\nMotionDynamics", "Audio+\nBallEvent", "MotionDynamics+\nBallEvent",
    "Audio+\nMotionDynamics+\nBallEvent"
]

acc = [69.96, 79.40, 72.06, 77.06, 70.53, 80.06, 79.87]

x = np.arange(len(labels))

plt.figure(figsize=(12, 5))

# ===================== 核心修改：分组上色 =====================
# 定义三组颜色（你可以随便改）
color_single = "#3498db"   # 单模态：蓝色
color_bi = "#e74c3c"       # 双模态：红色
color_tri = "#2ecc71"      # 三模态：绿色

# 给每个柱子分配对应颜色
bar_colors = [color_single]*3 + [color_bi]*3 + [color_tri]*1
bars = plt.bar(x, acc, color=bar_colors, edgecolor='black', linewidth=0.8)
# ===========================================================

plt.xticks(x, labels, rotation=0)
plt.ylabel("Mean Accuracy (%)")
plt.ylim(60, 85)

for b, v in zip(bars, acc):
    plt.text(b.get_x() + b.get_width()/2, v + 0.3, f"{v:.2f}",
             ha='center', va='bottom', fontsize=9)

# 分组标记
plt.axvline(2.5, linestyle='--', linewidth=1)
plt.axvline(5.5, linestyle='--', linewidth=1)
plt.text(1, 84, "Single-modal", ha='center', fontsize=10, color=color_single, weight='bold')
plt.text(4, 84, "Binary-modal", ha='center', fontsize=10, color=color_bi, weight='bold')
plt.text(6, 84, "Triple-modal", ha='center', fontsize=10, color=color_tri, weight='bold')

plt.tight_layout()
plt.show()


# ========== Figure 2: gating effect ==========
labels2 = [
    "BallEvent",
    "Audio+\nBallEvent",
    "MotionDynamics+\nBallEvent",
    "Audio+\nMotionDynamics+\nBallEvent"
]

no_gate = [72.43, 70.75, 77.00, 78.57]
gate    = [71.94, 70.31, 79.30, 79.10]
delta   = [g - n for g, n in zip(gate, no_gate)]

x = np.arange(len(labels2))
w = 0.35

plt.figure(figsize=(10, 5))
bars1 = plt.bar(x - w/2, no_gate, width=w, label="No gate")
bars2 = plt.bar(x + w/2, gate, width=w, label="Gate")

plt.xticks(x, labels2)
plt.ylabel("Mean Accuracy (%)")
plt.ylim(68, 82)
plt.legend()

for i in range(len(labels2)):
    ymax = max(no_gate[i], gate[i])
    plt.text(x[i], ymax + 0.4, f"{delta[i]:+.2f}%",
             ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()