import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 1. PRBS7 Generator
def generate_prbs7(length=127):
    state = np.array([1, 1, 1, 1, 1, 1, 1])
    bits = []
    for _ in range(length):
        feedback = state[6] ^ state[5]
        bits.append(state[6])
        state = np.roll(state, 1)
        state[0] = feedback
    return np.array(bits)

# 2. Signal Preparation
samples_per_bit = 50
num_cycles = 50
bits = generate_prbs7()
full_bit_stream = np.tile(bits, num_cycles)

# Ideal Signal
t_signal_ideal = np.repeat(full_bit_stream, samples_per_bit).astype(float)

# Noisy Signal with slight ISI (Inter-Symbol Interference)
sigma = 0.12
noisy_signal = t_signal_ideal + np.random.normal(0, sigma, len(t_signal_ideal))
noisy_signal = np.convolve(noisy_signal, np.ones(5)/5, mode='same') 

# 3. Animation Setup
fig = plt.figure(figsize=(12, 10))
gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.8])
ax_scroll = fig.add_subplot(gs[0])
ax_eye = fig.add_subplot(gs[1])
ax_pdf = fig.add_subplot(gs[2])

window_bits = 15
window_samples = window_bits * samples_per_bit

# --- Top Plot: Scrolling ---
line_ideal_scroll, = ax_scroll.plot([], [], color='orange', ls='--', lw=1, alpha=0.7, label='Original')
line_noisy_scroll, = ax_scroll.plot([], [], color='#2ecc71', lw=1.5, label='Noisy (sigma = 0.12)')
ax_scroll.set_xlim(0, window_samples)
ax_scroll.set_ylim(-0.5, 1.5)
ax_scroll.set_title("Live PRBS7 Stream")
ax_scroll.legend(loc='upper right')

# --- Middle Plot: Eye Diagram ---
num_persistence_lines = 40
eye_lines = [ax_eye.plot([], [], color='#3498db', alpha=0.1, lw=1)[0] for _ in range(num_persistence_lines)]
ax_eye.set_xlim(0, samples_per_bit * 2)
ax_eye.set_ylim(-0.4, 1.4)
ax_eye.set_title("Eye Diagram (2-Bit UI)")
#ax_eye.set_facecolor('#0f0f0f')

# --- Bottom Plot: PDF (Histogram) ---
# We initialize the histogram bars
bins = np.linspace(-0.5, 1.5, 100)
_, _, bar_container = ax_pdf.hist([], bins=bins, color='#e74c3c', alpha=0.7, density=True)
ax_pdf.set_xlim(-0.5, 1.5)
ax_pdf.set_ylim(0, 4)
ax_pdf.set_title("Amplitude Probability Density Function (PDF)")
ax_pdf.set_xlabel("Voltage / Amplitude")

def update(frame):
    # Update Scrolling
    start_idx = (frame * 20) % (len(noisy_signal) - window_samples)
    x_axis = np.arange(window_samples)
    line_ideal_scroll.set_data(x_axis, t_signal_ideal[start_idx : start_idx + window_samples])
    line_noisy_scroll.set_data(x_axis, noisy_signal[start_idx : start_idx + window_samples])
    
    # Update Eye
    line_idx = frame % num_persistence_lines
    trigger_point = np.random.randint(0, len(full_bit_stream) - 4) * samples_per_bit
    eye_segment = noisy_signal[trigger_point : trigger_point + (samples_per_bit * 2)]
    eye_lines[line_idx].set_data(np.arange(len(eye_segment)), eye_segment)
    
    # Update PDF (Calculate histogram of the current window)
    # We clear and redraw the PDF for the animation effect
    ax_pdf.cla()
    ax_pdf.set_xlim(-0.5, 1.5)
    ax_pdf.set_ylim(0, 4)
    ax_pdf.set_title("Amplitude Probability Density Function (PDF)")
    # Using the current window for the PDF to make it "live"
    current_window = noisy_signal[start_idx : start_idx + window_samples]
    ax_pdf.hist(current_window, bins=bins, color='#e74c3c', alpha=0.7, density=True)
    
    return [line_ideal_scroll, line_noisy_scroll] + eye_lines

ani = FuncAnimation(fig, update, frames=200, interval=30, blit=False) # blit=False because we clear ax_pdf
print("Saving animation... this may take a minute.")

# To save as an MP4 (High quality, requires FFmpeg)
try:
    ani.save('prbs7_analysis.mp4', writer='ffmpeg', fps=30, dpi=80)
    print("Save complete: prbs7_analysis.mp4")
except Exception as e:
    print(f"Error saving MP4: {e}")
    # Fallback to GIF if FFmpeg is missing but Pillow is installed
    ani.save('prbs7_analysis.gif', writer='pillow', fps=30)
    print("Save complete: prbs7_analysis.gif")
plt.tight_layout()
plt.show()