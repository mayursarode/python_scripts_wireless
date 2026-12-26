
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ==========================================
# 1. Simulation Parameters
# ==========================================
fs = 8e9               # 8 GS/s sampling rate (integer sps for 125, 200, and 800 MBd)
sim_duration = 200e-6  # 200 us record for smooth FFT/PSD averaging (1.6M samples)

baud_100_1000 = 125e6  # 100BASE-TX and 1000BASE-T run at 125 MBd
baud_2p5g = 200e6      # 2.5GBASE-T (IEEE 802.3bz) runs at 200 MBd
baud_10g = 800e6       # 10GBASE-T (IEEE 802.3an) runs at 800 MBd

sps_125 = int(fs / baud_100_1000)   # 64 samples/symbol (8.00 ns/symbol)
sps_2p5g = int(fs / baud_2p5g)      # 40 samples/symbol (5.00 ns/symbol)
sps_10g = int(fs / baud_10g)        # 10 samples/symbol (1.25 ns/symbol)

num_sym_125 = int(sim_duration * baud_100_1000)   # 25,000 symbols
num_sym_2p5g = int(sim_duration * baud_2p5g)      # 40,000 symbols
num_sym_10g = int(sim_duration * baud_10g)        # 160,000 symbols

rng = np.random.default_rng(42)

# ==========================================
# 2. Generate 100BASE-TX (Scrambled MLT-3)
# ==========================================
# Approximate 4B5B + scrambled stream as random bits with transition probabilities
bits = rng.integers(0, 2, size=num_sym_125)
mlt3_states = np.array([0, 1, 0, -1], dtype=float)
state_idx = 0
mlt3_symbols = np.zeros(num_sym_125)

for i, b in enumerate(bits):
    if b == 1:
        state_idx = (state_idx + 1) % 4
    mlt3_symbols[i] = mlt3_states[state_idx]

# Upsample to rectangular symbols (zero-order hold)
tx100_rect = np.repeat(mlt3_symbols, sps_125)

# Apply realistic 100BASE-TX rise/fall time (~4 ns -> LPF ~95 MHz)
sos_100 = signal.butter(2, 95e6, btype='low', fs=fs, output='sos')
tx100 = signal.sosfiltfilt(sos_100, tx100_rect)

# ==========================================
# 3. Generate 1000BASE-T (PAM-5 + Pulse Shaping)
# ==========================================
# 4D-PAM5 scrambled symbols mapped across 5 levels
pam5_levels = np.array([-2, -1, 0, 1, 2], dtype=float) / 2.0  # Normalized to [-1, 1]
pam5_symbols = rng.choice(pam5_levels, size=num_sym_125)

# Upsample and apply pulse shaping (sharper roll-off to fit Cat5e ~100 MHz)
tx1000_rect = np.repeat(pam5_symbols, sps_125)
sos_1000 = signal.butter(4, 65e6, btype='low', fs=fs, output='sos')
tx1000 = signal.sosfiltfilt(sos_1000, tx1000_rect)

# ==========================================
# 4. Generate 2.5GBASE-T (PAM-16 @ 200 MBd)
# ==========================================
# IEEE 802.3bz uses 16-level PAM (DSQ128 + LDPC + THP) at 200 MBd over 4 pairs
pam16_levels = np.arange(-15, 16, 2, dtype=float) / 15.0  # 16 levels in [-1, 1]
pam16_2p5g_symbols = rng.choice(pam16_levels, size=num_sym_2p5g)
# Ensure the first 16 displayed symbols visit all 16 discrete PAM-16 levels
pam16_2p5g_symbols[:16] = rng.permutation(pam16_levels)

# Upsample and shape to fit Cat5e 100 MHz Nyquist bandwidth
tx2p5g_rect = np.repeat(pam16_2p5g_symbols, sps_2p5g)
sos_2p5g = signal.butter(4, 105e6, btype='low', fs=fs, output='sos')
tx2p5g = signal.sosfiltfilt(sos_2p5g, tx2p5g_rect)

# ==========================================
# 5. Generate 10GBASE-T (PAM-16 @ 800 MBd)
# ==========================================
# IEEE 802.3an uses 16-level PAM (DSQ128 + LDPC + THP) at 800 MBd over 4 pairs
pam16_10g_symbols = rng.choice(pam16_levels, size=num_sym_10g)
# Ensure the first 16 displayed symbols visit all 16 discrete PAM-16 levels
pam16_10g_symbols[:16] = rng.permutation(pam16_levels)

# Upsample and shape to fit Cat6A 400 MHz Nyquist / 500 MHz channel bandwidth
tx10g_rect = np.repeat(pam16_10g_symbols, sps_10g)
sos_10g = signal.butter(4, 420e6, btype='low', fs=fs, output='sos')
tx10g = signal.sosfiltfilt(sos_10g, tx10g_rect)

# ==========================================
# 6. Compute Power Spectral Density (PSD)
# ==========================================
nperseg = 16384  # ~488 kHz RBW at 8 GS/s
freqs, psd_100 = signal.welch(tx100, fs=fs, window='hann', nperseg=nperseg)
_, psd_1000 = signal.welch(tx1000, fs=fs, window='hann', nperseg=nperseg)
_, psd_2p5g = signal.welch(tx2p5g, fs=fs, window='hann', nperseg=nperseg)
_, psd_10g = signal.welch(tx10g, fs=fs, window='hann', nperseg=nperseg)

# Convert to dB normalized to each signal's own peak
psd_100_db = 10 * np.log10(psd_100 / np.max(psd_100) + 1e-12)
psd_1000_db = 10 * np.log10(psd_1000 / np.max(psd_1000) + 1e-12)
psd_2p5g_db = 10 * np.log10(psd_2p5g / np.max(psd_2p5g) + 1e-12)
psd_10g_db = 10 * np.log10(psd_10g / np.max(psd_10g) + 1e-12)

# Helper to compute fraction of total energy above a cutoff frequency
def energy_above(freqs, psd, f_cutoff):
    df = freqs[1] - freqs[0]
    total = np.sum(psd) * df
    above = np.sum(psd[freqs >= f_cutoff]) * df
    return 100.0 * above / total

print("--- Out-of-Band / Upper-Band Energy Comparison ---")
print(f"100BASE-TX  energy > 62.5 MHz: {energy_above(freqs, psd_100, 62.5e6):.2f}%")
print(f"100BASE-TX  energy > 100 MHz:  {energy_above(freqs, psd_100, 100e6):.2f}%")
print(f"1000BASE-T  energy > 62.5 MHz: {energy_above(freqs, psd_1000, 62.5e6):.2f}%")
print(f"1000BASE-T  energy > 100 MHz:  {energy_above(freqs, psd_1000, 100e6):.2f}%")
print(f"2.5GBASE-T  energy > 100 MHz:  {energy_above(freqs, psd_2p5g, 100e6):.2f}%")
print(f"2.5GBASE-T  energy > 200 MHz:  {energy_above(freqs, psd_2p5g, 200e6):.2f}%")
print(f"10GBASE-T   energy > 400 MHz:  {energy_above(freqs, psd_10g, 400e6):.2f}%")
print(f"10GBASE-T   energy > 500 MHz:  {energy_above(freqs, psd_10g, 500e6):.2f}%")

# ==========================================
# 7. Plot Time-Domain (Discrete Levels) & Frequency-Domain (Pulse-Shaped PSD)
# ==========================================
def discrete_step_xy(symbols, baud_rate, n_symbols):
    """Build exact stair-step (t_ns, y) arrays for n_symbols discrete symbols."""
    t_edges_ns = np.arange(n_symbols + 1) / baud_rate * 1e9
    y_steps = np.append(symbols[:n_symbols], symbols[n_symbols - 1])
    return t_edges_ns, y_steps

def style_discrete_time_axis(ax, symbols, baud_rate, n_symbols, levels, level_scale, color, title, label, right_ylabel):
    """Plot a discrete stair-step waveform with horizontal level guides and per-symbol labels."""
    t_ns, y_steps = discrete_step_xy(symbols, baud_rate, n_symbols)
    t_mid_ns = (np.arange(n_symbols) + 0.5) / baud_rate * 1e9
    for lvl in levels:
        ax.axhline(lvl, color='gray', linestyle=':', linewidth=0.6, alpha=0.35)
    ax.step(t_ns, y_steps, where='post', color=color, label=label, linewidth=1.8)
    ax.plot(t_mid_ns, symbols[:n_symbols], 'o', color=color, markersize=3.5)

    for tm, yv in zip(t_mid_ns, symbols[:n_symbols]):
        int_lvl = int(round(yv * level_scale))
        lbl_txt = f'{int_lvl:+d}' if int_lvl != 0 else '0'
        va = 'top' if yv >= 0.85 else 'bottom'
        dy = -0.07 if va == 'top' else 0.06
        ax.text(tm, yv + dy, lbl_txt, ha='center', va=va, fontsize=6.5, color='#222222')

    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel('Time (ns)')
    ax.set_ylabel('Norm. Level (V)')
    ax.set_xlim(0, t_ns[-1])
    ax.set_ylim(-1.22, 1.58)
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.grid(True, axis='x', alpha=0.35)
    ax.legend(loc='upper right', fontsize=8.5)

    ax_right = ax.twinx()
    ax_right.set_ylim(-1.22 * level_scale, 1.58 * level_scale)
    ax_right.set_yticks(np.round(levels * level_scale).astype(int))
    ax_right.tick_params(axis='y', labelsize=6.5 if len(levels) > 5 else 8, colors='dimgray')
    ax_right.set_ylabel(right_ylabel, fontsize=8, color='dimgray')

fig = plt.figure(figsize=(16, 10.5), constrained_layout=True)
outer_gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0])
label_bbox = dict(facecolor='white', alpha=0.7, edgecolor='none', pad=0.8)

# --- Left Column Top: 100BASE-TX & 1000BASE-T ---
# Separate stacked time-domain plots for 100BASE-TX (MLT-3) and 1000BASE-T (PAM-5)
left_time_gs = outer_gs[0, 0].subgridspec(2, 1, hspace=0.15)
ax_t_100 = fig.add_subplot(left_time_gs[0, 0])
ax_t_1000 = fig.add_subplot(left_time_gs[1, 0])

style_discrete_time_axis(
    ax_t_100,
    mlt3_symbols,
    baud_100_1000,
    n_symbols=25,
    levels=np.array([-1.0, 0.0, 1.0]),
    level_scale=1,
    color='#1f77b4',
    title='100BASE-TX Discrete MLT-3 Levels (200 ns / 25 Symbols)',
    label='100BASE-TX (MLT-3: 3 levels, 125 MBd)',
    right_ylabel='MLT-3 Level',
)
style_discrete_time_axis(
    ax_t_1000,
    pam5_symbols,
    baud_100_1000,
    n_symbols=25,
    levels=pam5_levels,
    level_scale=2,
    color='#ff7f0e',
    title='1000BASE-T Discrete PAM-5 Levels (200 ns / 25 Symbols)',
    label='1000BASE-T (PAM-5: 5 levels, 125 MBd)',
    right_ylabel='PAM-5 Level',
)

# --- Right Column Top: 2.5GBASE-T & 10GBASE-T ---
# Separate stacked time-domain plots so all 16 PAM-16 levels are visible for both rates
right_time_gs = outer_gs[0, 1].subgridspec(2, 1, hspace=0.15)
ax_t_2p5g = fig.add_subplot(right_time_gs[0, 0])
ax_t_10g = fig.add_subplot(right_time_gs[1, 0])

style_discrete_time_axis(
    ax_t_2p5g,
    pam16_2p5g_symbols,
    baud_2p5g,
    n_symbols=16,
    levels=pam16_levels,
    level_scale=15,
    color='#2ca02c',
    title='2.5GBASE-T Discrete PAM-16 Levels (80 ns / 16 Symbols — All 16 Levels)',
    label='2.5GBASE-T (PAM-16, 200 MBd)',
    right_ylabel='PAM-16 Level',
)
style_discrete_time_axis(
    ax_t_10g,
    pam16_10g_symbols,
    baud_10g,
    n_symbols=16,
    levels=pam16_levels,
    level_scale=15,
    color='#d62728',
    title='10GBASE-T Discrete PAM-16 Levels (20 ns / 16 Symbols — All 16 Levels)',
    label='10GBASE-T (PAM-16, 800 MBd)',
    right_ylabel='PAM-16 Level',
)

# --- Bottom Row (Full Width): Combined Spectrum / PSD Comparison ---
ax_f_all = fig.add_subplot(outer_gs[1, :])
f_mhz = freqs / 1e6
ax_f_all.plot(f_mhz, psd_100_db, color='#1f77b4', label='100BASE-TX (MLT-3, 125 MBd)', linewidth=1.6)
ax_f_all.plot(f_mhz, psd_1000_db, color='#ff7f0e', label='1000BASE-T (PAM-5, 125 MBd)', linewidth=1.6, alpha=0.9)
ax_f_all.plot(f_mhz, psd_2p5g_db, color='#2ca02c', label='2.5GBASE-T (PAM-16, 200 MBd)', linewidth=1.6, alpha=0.9)
ax_f_all.plot(f_mhz, psd_10g_db, color='#d62728', label='10GBASE-T (PAM-16, 800 MBd)', linewidth=1.6, alpha=0.85)

for f_mark, label in [
    (31.25, '31.25 MHz (100M Fund.)'),
    (62.5, '62.5 MHz (100M/1G Nyquist)'),
    (100, '100 MHz (2.5G Nyquist / Cat5e)'),
    (125, '125 MHz (100M/1G Baud Null)'),
    (200, '200 MHz (2.5G Baud Null)'),
    (400, '400 MHz (10G Nyquist)'),
    (500, '500 MHz (Cat6A Limit)'),
    (800, '800 MHz (10G Baud Null)'),
]:
    ax_f_all.axvline(f_mark, color='gray', linestyle='--', linewidth=1, alpha=0.65)
    ax_f_all.text(f_mark + 4, -5, label, rotation=90, va='top', fontsize=8, color='dimgray', bbox=label_bbox)

ax_f_all.set_title('Combined Pulse-Shaped Normalized PSD: 100BASE-TX / 1000BASE-T / 2.5GBASE-T / 10GBASE-T (DC to 1000 MHz)')
ax_f_all.set_xlabel('Frequency (MHz)')
ax_f_all.set_ylabel('Relative Power (dB)')
ax_f_all.set_xlim(0, 1000)
ax_f_all.set_ylim(-60, 3)
ax_f_all.grid(True, alpha=0.3)
ax_f_all.legend(loc='upper right', fontsize=9)

# ==========================================
# 8. Separate Figure: Gaussian Frequency Distributions for All 4 Standards
# ==========================================
def plot_gaussian_freq_dist(ax, f_mhz, psd, color, title, x_max, markers):
    """Fit and plot a Gaussian frequency distribution from a signal's linear PSD."""
    df_mhz = f_mhz[1] - f_mhz[0]
    pdf = psd / (np.sum(psd) * df_mhz)

    mu = np.sum(f_mhz * pdf) * df_mhz
    sigma = np.sqrt(np.sum(((f_mhz - mu) ** 2) * pdf) * df_mhz)

    f_gauss = np.linspace(0, x_max, 1000)
    gauss = (1.0 / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((f_gauss - mu) / sigma) ** 2)

    low_1s, high_1s = max(0.0, mu - sigma), mu + sigma
    low_2s, high_2s = max(0.0, mu - 2.0 * sigma), mu + 2.0 * sigma

    # Empirical linear spectral density for reference
    ax.fill_between(f_mhz, pdf, color=color, alpha=0.12, label='Simulated Spectral Density (Empirical PDF)')
    ax.plot(f_mhz, pdf, color=color, linestyle='--', linewidth=1.1, alpha=0.55)

    # Fitted Gaussian curve and shaded ±1σ / ±2σ bands
    ax.plot(f_gauss, gauss, color=color, linewidth=2.2, label=f'Gaussian Fit (μ={mu:.1f} MHz, σ={sigma:.1f} MHz)')

    mask_1s = (f_gauss >= low_1s) & (f_gauss <= high_1s)
    mask_2s = (f_gauss >= low_2s) & (f_gauss <= high_2s)
    ax.fill_between(f_gauss[mask_2s], gauss[mask_2s], color=color, alpha=0.14, label=f'±2σ Band ({low_2s:.1f}–{high_2s:.1f} MHz)')
    ax.fill_between(f_gauss[mask_1s], gauss[mask_1s], color=color, alpha=0.30, label=f'±1σ Most Common ({low_1s:.1f}–{high_1s:.1f} MHz)')

    # Peak / mean marker
    y_peak = max(np.max(gauss), np.max(pdf))
    ax.axvline(mu, color=color, linestyle='-', linewidth=1.5, alpha=0.95)
    ax.text(
        mu + x_max * 0.012,
        np.max(gauss) * 0.96,
        f'Mean\n{mu:.1f} MHz',
        fontsize=8.5,
        fontweight='bold',
        color=color,
        va='top',
        bbox=label_bbox,
    )

    for f_mark, text in markers:
        ax.axvline(f_mark, color='gray', linestyle='--', linewidth=1.0, alpha=0.75)
        ax.text(f_mark + x_max * 0.01, y_peak * 0.45, text, rotation=90, va='center', fontsize=8, color='dimgray', bbox=label_bbox)

    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel('Frequency (MHz)')
    ax.set_ylabel('Probability Density (1 / MHz)')
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_peak * 1.25)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=7.8)

    return mu, sigma, (low_1s, high_1s), (low_2s, high_2s)

fig_gauss, axes_g = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
fig_gauss.suptitle('Ethernet Base-T Frequency Distributions — Gaussian Approximation vs. Simulated PDF', fontsize=13, fontweight='bold')

gauss_specs = [
    (
        axes_g[0, 0],
        '100BASE-TX',
        psd_100,
        '#1f77b4',
        '100BASE-TX (100 Mbps, MLT-3) Frequency Distribution',
        150,
        [(31.25, '31.25 MHz (Fund.)'), (62.5, '62.5 MHz (Nyquist)'), (125.0, '125 MHz (Baud Null)')],
    ),
    (
        axes_g[0, 1],
        '1000BASE-T',
        psd_1000,
        '#ff7f0e',
        '1000BASE-T (1 Gbps, PAM-5) Frequency Distribution',
        125,
        [(62.5, '62.5 MHz (Nyquist)'), (100.0, '100 MHz (Cat5e Limit)')],
    ),
    (
        axes_g[1, 0],
        '2.5GBASE-T',
        psd_2p5g,
        '#2ca02c',
        '2.5GBASE-T (2.5 Gbps, PAM-16) Frequency Distribution',
        225,
        [(100.0, '100 MHz (Nyquist / Cat5e)'), (200.0, '200 MHz (Baud Null)')],
    ),
    (
        axes_g[1, 1],
        '10GBASE-T ',
        psd_10g,
        '#d62728',
        '10GBASE-T (10 Gbps, PAM-16) Frequency Distribution',
        850,
        [(400.0, '400 MHz (Nyquist)'), (500.0, '500 MHz (Cat6A Limit)'), (800.0, '800 MHz (Baud Null)')],
    ),
]

print("\n--- Gaussian Frequency Distribution Summary ---")
for ax_g, name, psd, color, title, x_max, markers in gauss_specs:
    mu, sigma, band_1s, band_2s = plot_gaussian_freq_dist(ax_g, f_mhz, psd, color, title, x_max, markers)
    print(
        f"{name}: μ = {mu:6.2f} MHz, σ = {sigma:6.2f} MHz | "
        f"±1σ: {band_1s[0]:5.1f}–{band_1s[1]:5.1f} MHz | "
        f"±2σ: {band_2s[0]:5.1f}–{band_2s[1]:5.1f} MHz"
    )

plt.show()