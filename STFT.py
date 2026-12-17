# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theotim Barbier, laboratoire i3S, Université Côte d'Azur, CNRS

import numpy as np

def HanningWindow(windowLength):
    # Compute a Hanning window of length windowLength.
    window = np.zeros(windowLength)
    for i in range(windowLength):
        window[i] = (1-np.cos(2 * np.pi * (i+1) / (windowLength+1))) / 2
    return window

def STFTComputeUsingFFT(x, frameNumber, window, overlap):
    # Compute the STFT of signal x considering the number of frame, the window used and overlap parameter.
    # This version use FFT so the number of frequency is equal to the length of the window.
    N = len(window)
    hop = int(N * overlap)
    stftResult = np.zeros((frameNumber, N), dtype=complex)
    for tau in range(frameNumber):
        shift = tau * hop
        frame = x[shift:shift+N] * window
        stftResult[tau, :] = np.fft.fft(frame)
    return stftResult

def ISTFTComputeUsingFFT(stft_matrix, window, overlap):
    # Compute the inverse STFT of signal x considering the window used and overlap parameter.
    # This version use FFT so the number of frequency is equal to the length of the window.
    num_frames, N = stft_matrix.shape
    hop = int(N * overlap)
    
    signal_length = hop * (num_frames - 1) + N
    x_reconstructed = np.zeros(signal_length)
    window_sum = np.zeros(signal_length)

    for tau in range(num_frames):
        start = tau * hop
        frame = np.fft.ifft(stft_matrix[tau]).real
        x_reconstructed[start:start+N] += frame
        window_sum[start:start+N] += window
    nonzero = window_sum > 1e-10
    x_reconstructed[nonzero] /= window_sum[nonzero]
    return x_reconstructed



