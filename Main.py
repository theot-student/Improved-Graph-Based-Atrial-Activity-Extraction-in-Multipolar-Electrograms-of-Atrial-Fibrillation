# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theotim Barbier, laboratoire i3S, Université Côte d'Azur, CNRS

import random
import numpy as np
import STFT
import GAE, EquivalentGAE, SGAE, OSGAE
import GAE_MonteCarlo, OSGAE_MonteCarlo
import metrics
import matplotlib.pyplot as plt
import OpenData
from os.path import dirname, join as pjoin
import sys
np.set_printoptions(threshold=sys.maxsize)

random.seed(9001)

mu = 0.07
c = 0.2
E_lim1 = 30
E_lim2 = 1.4155


#============Whole signal experiment==============
#GAE algorithm
"""aaGAE, nmseGAE, ccGAE = GAE.main(c=c,mu=mu,E_lim1=E_lim1)
aaEqGAE, nmseEqGAE, ccEqGAE = EquivalentGAE.main(c=c,mu=mu,E_lim1=E_lim1)
aaSGAE, nmseSGAE, ccSGAE = SGAE.main(c=c,mu=mu,E_lim2=E_lim2)
aaOSGAE, nmseOSGAE, ccOSGAE = OSGAE.main(c=c,mu=mu,E_lim=E_lim2)

#Plot result 
groundTruthFile='pureaa1.mat'
mat_fname = pjoin("", groundTruthFile)
if groundTruthFile[-4:]=='.mat':
    aaMat = OpenData.OpenDataFromMatlab(mat_fname)

i = int(random.random()*63)
plt.figure(figsize=(8, 5))
plt.plot(aaGAE[i],label="Computed AA GAE")
plt.plot(aaEqGAE[i],label="Computed AA equivalent GAE",linestyle='dashed')
plt.plot(aaSGAE[i],label="Computed AA SGAE",linestyle=':')
plt.plot(aaOSGAE[i],label="Computed AA OSGAE",linestyle=':')
plt.plot(aaMat[i],label="Real AA", linestyle='dashed')
#plt.plot(egmMat[i],label="MeasuredAtrialActivity", linestyle='dashed',linewidth=0.5)
plt.xlabel("time(ms)")
plt.ylabel("signal activation potential")
plt.title("Signal at node " + str(i))
plt.legend()
plt.grid(True)
plt.show()
"""
#==============Monte Carlo simulations==================
# Code for computing the Monte carlo simulation presented in figure 3
alphas = [4.8651097, 2.73585224, 1.53848277, 0.86515244]
betas = [0.57934109, 0.32578744, 0.18320374, 0.10302303, 0.05793411, 0.03257874]
# Warning: Experiments with Monte Carlo take time

#aaGAE, nmseGAE, ccGAE = GAE_MonteCarlo.main(alphas,betas, gamma=1, mu=0.07, c=0.5, E_lim1=30)
#aaSGAE, nmseOSGAE, ccOSGAE = OSGAE_MonteCarlo.main(False,alphas,betas, gamma=1, mu=0.07, c=0.5, E_lim=1.4155)
#aaSGAE, nmseSGAE, ccSGAE = OSGAE_MonteCarlo.main(False,alphas,betas, gamma=1, mu=0.07, c=0.5, E_lim=1.4155,window=STFT.HanningWindow(1),overlap=0)
#aaOSGAE, nmseOSGAE, ccOSGAE = OSGAE_MonteCarlo.main(True,alphas,betas, gamma=1, mu=0.07, c=0.5, E_lim=1.4155)

#===============Plot result Monte Carlo=================
avrs = np.array(['AVR (dB) = -15','AVR (dB) = -10','AVR (dB) = -5','AVR (dB) = 0'])
snrs = np.array([-10,-5,0,5,10,15])


nmse1 = np.load('results/GAE_c=0.5_mu=0.07_thresh=30_nmse_MC.npy')
cc1 = np.load('results/GAE_c=0.5_mu=0.07_thresh=30_cc_MC.npy')

nmse2 = np.load('results/SGAE_VAD-2_mu=0.07_c=0.5_E_lim=1.4155_Tm=100_MC_nmse.npy')
cc2 = np.load('results/SGAE_VAD-2_mu=0.07_c=0.5_E_lim=1.4155_Tm=100_MC_cc.npy')

nmse3 = np.load('results/SGAE_VAD-2_mu=0.07_c=0.5_E_lim=1.4155_Tm=1_MC_nmse.npy')
cc3 = np.load('results/SGAE_VAD-2_mu=0.07_c=0.5_E_lim=1.4155_Tm=1_MC_cc.npy')

nmse4 = np.load('results/OSGAE_VAD-2_c=0.5_E_lim=1.4155_Tm=100_MC_nmse.npy')
cc4 = np.load('results/OSGAE_VAD-2_c=0.5_E_lim=1.4155_Tm=100_MC_cc.npy')


avrId=3
fontsize=34
fontsizeLegend = 26
markerSize = 20
markerSizeLegend = 14
numSize = 22
nmse1 = nmse1.reshape((len(avrs),len(snrs),-1))
nmse2 = nmse2.reshape((len(avrs),len(snrs),-1))
nmse3 = nmse3.reshape((len(avrs),len(snrs),-1))
nmse4 = nmse4.reshape((len(avrs),len(snrs),-1))

nmses = [nmse1,nmse2,nmse3,nmse4]
nmseMeans = [10*np.log10(np.mean(nmse1,axis=2)),10*np.log10(np.mean(nmse2,axis=2)),10*np.log10(np.mean(nmse3 ,axis=2)),10*np.log10(np.mean(nmse4 ,axis=2))]
title = ['method | $\sigma_{over}$ | $T_m$','GAE     \u2004\u2006| 0.5   | 100', 'SGAE   \u2004\u2006| 0.5   |100','SGAE   \u2004\u2006| 0      | 1','OSGAE \u2006\u2006| 0.5   | 100']




colors = ['red', 'blue', 'orange', 'purple']
markers = ['','+','x','^','o']
linestyles = ['','dotted','dashed','dashdot','solid']
fig, ax1 = plt.subplots(1,1)
plt.grid(True)
for avr in range(len(avrs)):
    for i in range(len(nmses)):
        if i == len(nmses) - 1:
            ax1.plot(snrs[2:],nmseMeans[i][avr,2:],color=colors[avr],marker=markers[i+1],label='{}, {}'.format(avrs[avr],title[i+1]),linestyle=linestyles[i+1],markersize=markerSize,markerfacecolor='none',linewidth = 2.5)
        else:
            ax1.plot(snrs[2:],nmseMeans[i][avr,2:],color=colors[avr],marker=markers[i+1],label='{}, {}'.format(avrs[avr],title[i+1]),linestyle=linestyles[i+1],markersize=markerSize,markerfacecolor='none')


# Proxy artists
color_proxies = [
    plt.Line2D([0], [0], color=color, marker="", linestyle="-", label=group)
    for group, color in zip(avrs, colors)
]
marker_proxies = [
    plt.Line2D([0], [0], color="black", marker=marker, markerfacecolor='none', linestyle=ls, label=category, markersize=markerSizeLegend)
    for category, marker, ls in zip(title, markers, linestyles)
]

# Add first legend (colors) and save it as an artist
first_legend = ax1.legend(handles=marker_proxies , loc="lower left",bbox_to_anchor=(0.005, 0.005), borderaxespad=0.0, fontsize=fontsizeLegend)
fig.add_artist(first_legend)

# Add second legend (markers)
ax1.legend(handles=color_proxies, loc="lower left",bbox_to_anchor=(0.32, 0.005), borderaxespad=0.0,fontsize=fontsizeLegend)


ax1.set_xlabel('SNR (dB)',fontsize=fontsize)
ax1.set_ylabel('NMSE (dB)',fontsize=fontsize)


ax1.tick_params(axis='both', labelsize=numSize)


fig, ax2 = plt.subplots(1,1)
plt.grid(True)
cc1 = cc1.reshape((len(avrs),len(snrs),-1))
cc2 = cc2.reshape((len(avrs),len(snrs),-1))
cc3 = cc3 .reshape((len(avrs),len(snrs),-1))
cc4 = cc4 .reshape((len(avrs),len(snrs),-1))

ccs = [cc1,cc2,cc3,cc4]
ccMeans = [10*np.log10(np.mean(cc1,axis=2)),10*np.log10(np.mean(cc2,axis=2)),10*np.log10(np.mean(cc3 ,axis=2)),10*np.log10(np.mean(cc4 ,axis=2))]


for avr in range(len(avrs)):
    for i in range(len(ccs)):
        if i == len(ccs)-1:
            ax2.plot(snrs[2:],ccMeans[i][avr,2:],color=colors[avr],marker=markers[i+1],label='{}, {}'.format(avrs[avr],title[i+1]),linestyle=linestyles[i+1],markersize=markerSize,markerfacecolor='none',linewidth = 2.5)
        else:
            ax2.plot(snrs[2:],ccMeans[i][avr,2:],color=colors[avr],marker=markers[i+1],label='{}, {}'.format(avrs[avr],title[i+1]),linestyle=linestyles[i+1],markersize=markerSize,markerfacecolor='none')


# Add first legend (colors) and save it as an artist
first_legend = ax2.legend(handles=color_proxies, loc="lower right",bbox_to_anchor=(0.68, 0.005), borderaxespad=0.0,fontsize=fontsizeLegend)
ax2.add_artist(first_legend)

# Add second legend (markers)
ax2.legend(handles=marker_proxies , loc="lower right",bbox_to_anchor=(0.999, 0.001), borderaxespad=0.0,fontsize=fontsizeLegend)
ax2.set_xlabel('SNR (dB)',fontsize=fontsize)
ax2.set_ylabel('CC (dB)',fontsize=fontsize)
ax2.tick_params(axis='both', labelsize=numSize)

plt.show()