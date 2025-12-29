import matplotlib.pyplot as plt

# --- 1. LaTeX & Font Configuration ---
# "Proper LaTeX" configuration
# NOTE: This requires a LaTeX distribution (TeX Live, MiKTeX, etc.) installed on your system.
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

# --- 2. Data Setup ---
# X-axis data
kappa_p = [
    1e-6, 
    1.25e-6, 
    1.5e-6, 
    1.75e-6, 
    2e-6, 
    2.25e-6, 
    2.5e-6, 
    2.75e-6, 
    3e-6
]

# Annotation data
n_tilde = [ 10, 9, 7, 7, 6, 6, 4, 1, 1]

# Y-axis data (Series 1)
bfr_train = [
    93.99383572579096,
    93.96238286371268,
    93.57435834221559,
    93.59530665786075,
    93.820793170335,
    93.46455588866014,
    92.51351079224094,
    67.7608790234593,
    67.7608790234593
]

# Y-axis data (Series 2)
bfr_test = [
    93.89613420925052,
    93.9132711968098,
    93.47839026848543,
    93.52799401420535,
    93.78879429890316,
    93.51388195693298,
    92.40436581588436,
    68.37623242767972,
    68.37623242767972
]

# --- 3. Plotting Configuration ---
# Create the figure
fig, ax = plt.subplots(figsize=(8, 6))

# Plot BFR Train
ax.plot(kappa_p, bfr_train, marker='o', linestyle='-', linewidth=2, 
        label=r'\textsf{BFR Train}', color='#1f77b4', markersize=6)

# Plot BFR Test
ax.plot(kappa_p, bfr_test, marker='o', linestyle='--', linewidth=2, 
        label=r'\textsf{BFR Test}', color='#ff7f0e', markersize=6)

# --- 4. Annotations ---
# Loop through points to add n_tilde labels
for i, txt in enumerate(n_tilde):
    x_val = kappa_p[i]
    # We place the text slightly above the higher of the two points
    y_val = max(bfr_train[i], bfr_test[i])
    
    # Construct LaTeX string for the annotation
    # Since usetex=True, the entire string is processed by LaTeX
    label = r'$\tilde{n}_p=' + str(txt) + r'$'
    
    # For the last two points (where BFR drops significantly), 
    # we adjust position to ensure text doesn't overlap the line weirdly
    if i<8:
        xytext_offset = (0, 15) 
    else:
        xytext_offset = (0, -20) 

    if i==0:
        xytext_offset = (25, 15) 
    
    ax.annotate(label, 
                (x_val, y_val),
                xytext=xytext_offset, 
                textcoords='offset points',
                ha='center',
                # No explicit fontsize here so it inherits from rcParams, 
                # or set it explicitly if you want it different from axis labels
                fontsize=12,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7, ec="none"))

# --- 5. Formatting Axes & Legend ---

# Set Labels
ax.set_xlabel(r'$\kappa_p$')
ax.set_ylabel(r'BFR')
ax.set_title(r'BFR vs $\kappa_p$ with $\tilde{n}_p$ annotations')

# Set Axis Limits
ax.set_xlim(1e-6, 3e-6)
ax.set_ylim(60, 110)

# Legend
ax.legend(frameon=True)

# Format ticks
# Matplotlib with usetex=True handles scientific notation automatically,
# but we force it to look clean
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))
ax.grid()
# Ensure layout is tight so labels aren't cut off
plt.tight_layout()

plt.savefig('bfr_plot.pdf', format='pdf', bbox_inches='tight')

# Show the plot
plt.show()