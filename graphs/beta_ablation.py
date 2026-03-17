import matplotlib.pyplot as plt
import os

# Larger fonts for LaTeX / publication (readable when figure is scaled to column width)
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
})

# Data you reported
beta = [0.0, 0.3, 0.5, 0.7, 1.0]
ppl  = [30.63, 32.63, 32.76, 34.96, 35.81]
epochs = [40, 40, 40, 19, 19]  # current status

# Split by epoch count so we can style them differently
beta_40 = [b for b, e in zip(beta, epochs) if e == 40]
ppl_40  = [p for p, e in zip(ppl, epochs) if e == 40]

beta_19 = [b for b, e in zip(beta, epochs) if e == 19]
ppl_19  = [p for p, e in zip(ppl, epochs) if e == 19]

fig, ax = plt.subplots(figsize=(6.5, 4.2))

# Line connecting all points (overall trend)
ax.plot(beta, ppl, marker="o", linewidth=2, label="PPL (current)", markersize=8)

# Overlay markers to indicate different epoch budgets
ax.scatter(beta_40, ppl_40, s=100, marker="o", label="40 epochs", zorder=3)
ax.scatter(beta_19, ppl_19, s=100, marker="s", label="19 epochs (partial)", zorder=3)

ax.set_xlabel(r"$\beta$")
ax.set_ylabel("Test PPL (lower is better)")
ax.set_title(r"BigPatent Ablation: Effect of $\beta$ (fixed $\lambda=1.0$)")
ax.set_xticks(beta)
ax.tick_params(axis="both", which="major", labelsize=11)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

# Save figure next to this script (PDF with embedded fonts for LaTeX)
_out_dir = os.path.dirname(os.path.abspath(__file__))
plt.savefig(os.path.join(_out_dir, "beta_sweep.png"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(_out_dir, "beta_sweep.pdf"), bbox_inches="tight")
plt.show()
