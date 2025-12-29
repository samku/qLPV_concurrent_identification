import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Data
tau = [1e-5, 2.5e-5, 5e-5, 7.5e-5, 1e-4, 2.5e-4, 5e-4, 7.5e-4, 1e-3]
bfr_train = [97.17980138529138, 96.34560577843422, 96.1474605639234, 95.85770266119704, 95.3286456120661, 92.29520817142333, 91.73953855288521, 89.51467679626643, 89.33780462476852]
bfr_test = [94.29377495180998, 93.26968080445212, 92.69988929840245, 92.2506514310076, 91.67889686281252, 89.65957076323271, 87.84070521530212, 86.97777092888953, 82.56008967647972]
bfr_observer = [95.97517932056127, 95.83816386403541, 95.6232606583146, 95.70799627811763, 95.14637734091387, 95.52208800421809, 94.84805773660821, 94.22750136595688, 92.98810037406523]
r_theta = [76.2190067326261, 88.1744353710507, 67.67166675698375, 60.38097210170966, 60.02473723491723, 50.91048409206085, 54.290290336629226, 51.62953578773567, 33.16638168976256]

# Formatting to simulate LaTeX sans-serif
plt.rcParams.update({
    "text.usetex": True,             # Use external LaTeX renderer
    "font.family": "sans-serif",     # Use sans-serif fonts instead of serif
    "font.size": 18,                 # Base font size
    "axes.labelsize": 18,            # Axis label size
    "axes.titlesize": 18,            # Title size
    "xtick.labelsize": 14,           # X-tick label size
    "ytick.labelsize": 14,           # Y-tick label size
    "legend.fontsize": 14            # Legend font size
})

fig, ax1 = plt.subplots(figsize=(8, 4))

# Plot Left Axis (BFR) - All Blue with different markers
# Using a specific blue distinct from the default
color_bfr = 'tab:blue'
l1, = ax1.plot(tau, bfr_train, color=color_bfr, marker='o', linestyle='-', label=r'\textsf{BFR Train}')
l2, = ax1.plot(tau, bfr_test, color=color_bfr, marker='s', linestyle='--', label=r'\textsf{BFR Test}')
l3, = ax1.plot(tau, bfr_observer, color=color_bfr, marker='^', linestyle=':', label=r'\textsf{BFR Observer}')

ax1.set_xlabel(r'$\tau$', fontsize=12)
ax1.set_ylabel('BFR', color=color_bfr, fontsize=12, fontweight='bold')
ax1.tick_params(axis='y', labelcolor=color_bfr)
ax1.set_xscale('log') # Log scale is appropriate for the tau values provided

# Plot Right Axis (r_theta) - Visible Orange, Reversed Axis
ax2 = ax1.twinx()
color_r = 'darkorange' # A very visible orange
l4, = ax2.plot(tau, r_theta, color=color_r, marker='D', linestyle='-', linewidth=2, label=r'$\mathbf{r}(\Theta)$')

ax2.set_ylabel(r'$r_{\theta}$', color=color_r, fontsize=12, fontweight='bold')
ax2.tick_params(axis='y', labelcolor=color_r)

# Reverse the right y-axis (smallest on top)
ax2.invert_yaxis()

# Combine legends
lines = [l1, l2, l3, l4]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=False)

plt.title('Performance vs Tau', pad=40)
plt.tight_layout()
ax1.grid()

# Save the figure
plt.savefig('tau_performance_plot.pdf', format='pdf', bbox_inches='tight')
plt.show()