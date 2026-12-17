# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theotim Barbier, laboratoire i3S, Université Côte d'Azur, CNRS

import OpenData
from os.path import join as pjoin
import numpy as np

#Compute alphas and betas parameter form AVR and SNR values in dB.
AVRdB = np.array([-15,-10,-5,0]) #change with needed values
SNRdB = np.array([-10,-5,0,5,10,15]) #change with needed values

data_dir = pjoin("C:\\Users\\Rafael Costa\\Documents\\TheotimFolder\\GAE-master\\GAE-master")
mat_fname = pjoin(data_dir, 'pureaa1.mat')

AA = OpenData.OpenDataFromMatlab(mat_fname)

mat_fname = pjoin(data_dir, 'pureva1.mat')

VA = OpenData.OpenDataFromMatlab(mat_fname)

AVR = 10**(AVRdB/10)
SNR = 10**(SNRdB/10)

Pb = 1
Pa = np.mean(np.mean(np.square(AA),axis=1))
Pv = np.mean(np.mean(np.square(VA),axis=1))
alpha = np.sqrt(Pa/(AVR*Pv))
beta = np.sqrt(Pa/(SNR*Pb))

print(Pa)
print(Pv)
print(alpha)
print(beta)