# -*- coding: utf-8 -*-
"""
Created on Fri Jun 13 09:46:33 2025

@author: mayur.sarode
"""
import numpy as np
import matplotlib.pyplot as plt
import math
from scipy import signal
import csv

# Parameters
bit_rate = 10e3  # bits per second
carrier_freq = 1.8e6  # Hz
pwm_freq = 1.8e6  # PWM carrier frequency (Hz)
fs = pwm_freq * 4  # Sampling rate
num_symbols= 10
duration = num_symbols/bit_rate  # seconds

# Generate random bit stream
num_bits = int(bit_rate * duration)
bits = np.random.randint(0, 2, num_bits)
print("Bitstream:", bits)

delay_usec = 300
delay_bits = int(bit_rate * (delay_usec * 1e-6))  # bits to delay
num_bits = int(bit_rate * duration) 
data_bits = np.random.randint(0, 2, num_bits - delay_bits)

bits = np.concatenate([np.zeros(delay_bits, dtype=int), data_bits])
# Map bits to BPSK symbols: 0 -> +1, 1 -> -1
bpsk_symbols = 1 - 2 * bits  # Vectorized: 0->1, 1->-1
print (bpsk_symbols)

# Generate bit waveform for plotting
bit_waveform = np.repeat(bits, int(fs / bit_rate))
bit_t = np.arange(len(bit_waveform)) / fs

# Upsample BPSK symbols
samples_per_symbol = int(fs / bit_rate)
bpsk_upsampled = np.repeat(bpsk_symbols, samples_per_symbol)

# Time vector
t = np.arange(len(bpsk_upsampled)) / fs

# BPSK modulation
carrier = np.cos(2 * np.pi * carrier_freq * t)
bpsk_signal = bpsk_upsampled * carrier

# Normalize for PWM
bpsk_signal_norm = (bpsk_signal - bpsk_signal.min()) / (bpsk_signal.max() - bpsk_signal.min())

# Generate triangular carrier for PWM
triangular_carrier = 0.5 * (1 + signal.sawtooth(2 * np.pi * pwm_freq * t, width=0.5))

# PWM signal
pwm_signal = bpsk_signal_norm > triangular_carrier

with open("input_stream.csv", mode="w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow(bits)

with open("pwm_output.csv", mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Time (s)", "PWM Output"])
    for i in range(len(pwm_signal)):
        writer.writerow([t[i], int(pwm_signal[i])])
# Plot
plt.figure(figsize=(12, 10))

plt.subplot(4, 1, 1)
plt.step(bit_t, bit_waveform, where='post')
plt.title('Input Bitstream')
plt.ylabel('Bit')
plt.ylim(-1.5, 1.5)
plt.grid()

plt.subplot(4, 1, 2)
plt.plot(t, bpsk_signal_norm, label='Normalized BPSK')
#plt.plot(t[:1000], triangular_carrier[:1000], label='Triangular Carrier', alpha=0.7)
plt.title('PWM Modulation Input')
plt.ylabel('Normalized')
plt.legend()
plt.grid()

plt.subplot(4, 1, 3)
plt.plot(t, pwm_signal)
plt.title('PWM Output (BPSK Encoded)')
plt.xlabel('Time [s]')
plt.ylabel('PWM')
plt.grid()

plt.subplot(4, 1, 4)
plt.plot(t, bpsk_signal)
plt.title('BPSK Signal (Analog Composite)')
plt.ylabel('Amplitude')
plt.grid()

plt.tight_layout()
plt.show()

# Compute FFT for BPSK signal
# Compute FFT of the PWM signal
n = len(pwm_signal)
pwm_fft = np.fft.fft(pwm_signal)
pwm_fft = np.abs(pwm_fft[:n // 2])  # Take magnitude of first half
freqs = np.fft.fftfreq(n, d=1/fs)[:n // 2]  # Frequency axis

# Plot FFT
plt.figure(figsize=(10, 5))
plt.plot(freqs / 1e6, 20 * np.log10(pwm_fft / np.max(pwm_fft)))  # dB scale
plt.title('FFT of PWM Output Signal (BPSK Encoded)')
plt.xlabel('Frequency [MHz]')
plt.ylabel('Magnitude [dB]')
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