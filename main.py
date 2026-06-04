import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0, 2 * np.pi, 200)

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.suptitle("Matplotlib Demo", fontsize=16, fontweight="bold")

axes[0, 0].plot(x, np.sin(x), color="#4C72B0", linewidth=2)
axes[0, 0].set_title("Sine Wave")
axes[0, 0].set_xlabel("x")
axes[0, 0].set_ylabel("sin(x)")
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].plot(x, np.cos(x), color="#DD8452", linewidth=2)
axes[0, 1].set_title("Cosine Wave")
axes[0, 1].set_xlabel("x")
axes[0, 1].set_ylabel("cos(x)")
axes[0, 1].grid(True, alpha=0.3)

categories = ["A", "B", "C", "D", "E"]
values = [23, 45, 12, 67, 34]
colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
axes[1, 0].bar(categories, values, color=colors)
axes[1, 0].set_title("Bar Chart")
axes[1, 0].set_xlabel("Category")
axes[1, 0].set_ylabel("Value")
axes[1, 0].grid(True, alpha=0.3, axis="y")

np.random.seed(42)
scatter_x = np.random.randn(100)
scatter_y = scatter_x * 1.5 + np.random.randn(100) * 0.5
axes[1, 1].scatter(scatter_x, scatter_y, alpha=0.6, color="#4C72B0", edgecolors="white", linewidth=0.5)
axes[1, 1].set_title("Scatter Plot")
axes[1, 1].set_xlabel("x")
axes[1, 1].set_ylabel("y")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("output.png", dpi=150, bbox_inches="tight")
print("Chart saved to output.png")
