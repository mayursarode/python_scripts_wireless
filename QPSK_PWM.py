# -*- coding: utf-8 -*-
"""
Created on Fri Jun 13 09:46:33 2025

@author: mayur.sarode
"""
import numpy as np
import matplotlib.pyplot as plt
import math
from scipy import signal

# Parameters
bit_rate = 10*pow(10,3)      # bits per second
carrier_freq = 1.8*math.pow(10,6)
pwm_freq = 1.8*math.pow(10,6)  # PWM carrier frequency (Hz)
fs = pwm_freq * 4  # Sampling rate
duration = 0.002  # seconds

# Generate random bit stream
num_bits = int(bit_rate * duration)
bits = np.random.randint(0, 2, num_bits)
print (bits)
# QPSK Mapping (Gray coded): 00→0°, 01→90°, 11→180°, 10→270°
bit_pairs = bits.reshape(-1, 2)
print (bit_pairs)
symbol_map = {
    (0, 0): (1, 0),
    (0, 1): (0, 1),
    (1, 1): (-1, 0),
    (1, 0): (0, -1),
}

# Generate bit waveform for plotting
bit_waveform = np.repeat(bits, int(fs / bit_rate))  # Upsample each bit
bit_t = np.arange(len(bit_waveform)) / fs

I = []
Q = []
for pair in bit_pairs:
    i, q = symbol_map[tuple(pair)]
    I.append(i)
    Q.append(q)

# Upsample symbols
samples_per_symbol = int(fs / bit_rate / 2)
I_upsampled = np.repeat(I, samples_per_symbol)
Q_upsampled = np.repeat(Q, samples_per_symbol)

# Time vector
t = np.arange(len(I_upsampled)) / fs

# QPSK signal
carrier_cos = np.cos(2 * np.pi * carrier_freq * t)
carrier_sin = np.sin(2 * np.pi * carrier_freq * t)
qpsk_signal = I_upsampled * carrier_cos + Q_upsampled * carrier_sin

# Normalize for PWM
qpsk_signal_norm = (qpsk_signal - qpsk_signal.min()) / (qpsk_signal.max() - qpsk_signal.min())

# Generate triangular carrier for PWM
triangular_carrier = 0.5 * (1 + signal.sawtooth(2 * np.pi * pwm_freq * t, width=0.5))

# PWM signal
pwm_signal = qpsk_signal_norm > triangular_carrier

# Plot
plt.figure(figsize=(12, 10))

plt.subplot(4, 1, 1)
plt.step(bit_t, bit_waveform, where='post')
plt.title('Input Bitstream')
plt.ylabel('Bit')
plt.ylim(-1.5, 1.5)
plt.grid()

plt.subplot(4, 1, 2)
plt.plot(t[:1000], qpsk_signal_norm[:1000], label='Normalized QPSK')
plt.plot(t[:1000], triangular_carrier[:1000], label='Triangular Carrier', alpha=0.7)
plt.title('PWM Modulation Input')
plt.ylabel('Normalized')
plt.legend()
plt.grid()

plt.subplot(4, 1, 3)
plt.plot(t, pwm_signal)
plt.title('PWM Output (QPSK Encoded)')
plt.xlabel('Time [s]')
plt.ylabel('PWM')
plt.grid()


plt.subplot(4, 1, 4)
plt.plot(t[:1000], qpsk_signal[:1000])
plt.title('QPSK Signal (Analog Composite)')
plt.ylabel('Amplitude')
plt.grid()

plt.tight_layout()
plt.show()
# FFT of PWM signal
n = len(pwm_signal)
fft_result = np.fft.fft(pwm_signal)
fft_freqs = np.fft.fftfreq(n, d=1/fs)
fft_magnitude = np.abs(fft_result) / n
fft_magnitude_db = 20 * np.log10(fft_magnitude + 1e-12)  # Avoid log(0)

# Only take the positive frequencies
pos_mask = fft_freqs >= 0
fft_freqs_pos = fft_freqs[pos_mask]
fft_magnitude_db_pos = fft_magnitude_db[pos_mask]

# Plot FFT
plt.figure(figsize=(10, 5))
plt.plot(fft_freqs_pos / 1e6, fft_magnitude_db_pos)
plt.title('FFT of PWM Signal')
plt.xlabel('Frequency [MHz]')
plt.ylabel('Magnitude [dB]')
plt.grid()
plt.tight_layout()
plt.show()
