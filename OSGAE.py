# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theotim Barbier, laboratoire i3S, Université Côte d'Azur, CNRS

import time
import OpenData
import STFT
import GFT
from os.path import dirname, join as pjoin
import numpy as np
import LagrangianOptimizer
import metrics
from PanTompkins import Pan_Tompkins_QRS
import pandas as pd

def main(gamma=1, mu=0.07, c=0.14, dmu=0.1, E_lim=1.4155, variable_E_lim = False, Varc = False,
        E_limQuantile = 'Percent90', VAD = 'VAD-2', window = STFT.HanningWindow(100), overlap=0.5,
        dir="", signalFile='egm1.mat', coordFile='coord.mat', groundTruthFile='pureaa1.mat'):
    """
    Compute OSGAE (Algorithm 4) with the choice of ventricular activity detector (VAD-1 or 2), variable E_lim and c.
    parameter:
        gamma: float
            Float used for computing the distance weights in the Laplacian graph
        mu: float
            Lagrangian optimizer for minimization problem solving
        c: float
            Constraint constant of the minimization problem
        dmu: float
            Step of grid search for optimized mu
        E_lim: float
            E_lim use to check if the frame contain Ventricular activity.
        E_limQuantile : string
            Decide which Quantile to use to retain Ventricular activity (VA) frames with higher energy than the quantile frame (base is 90%). 
            Option are: "Percent{N}" where N is the percent of quantile of non VA frames.
        VAD : string
            Decide if the energy should be compute as equation (7) (VAD-1) or as equation (12) (VAD-2)
        variable_E_lim: bool
            Boolean to use a variable E_lim for VA energy check
        window: array
            Window used for computing weighting of reconstruction
        overlap: float
            Overlapping ratio of the frames (0.5 = 50% overlapping)
        dir: string
            path of the directory containing study files
        signalFile: string
            name of the file containing signal for atrial activity extraction
        coordFile: string
            name of coordinate position file of the electrode array
        groundTruthFile: string
            name of file containing ground truth of Atrial Activity. None if not provided.
    """
    t1 = time.time()

    # Open Egm file from matlab
    data_dir = pjoin(dir)
    mat_fname = pjoin(data_dir, signalFile)
    if signalFile[-4:]=='.mat':
        egmMat = OpenData.OpenDataFromMatlab(mat_fname)
    if signalFile[-4:]=='.npy':
        egmMat = np.load(mat_fname)

    signalLength = np.shape(egmMat)[1]
    electrodeNumber = np.shape(egmMat)[0]

    # Open electrodes coordinates from coord matlab file
    mat_fname = pjoin(data_dir, coordFile)
    if coordFile[-4:]=='.mat':
        coordMat = OpenData.OpenDataFromMatlab(mat_fname).astype(np.int64)
    if coordFile[-4:]=='.npy':
        coordMat = np.load(mat_fname).astype(np.int64)

    # Compute graph Laplacian and eigenvalues
    if np.shape(coordMat)[0] != electrodeNumber:
        return float('NaN'), float('NaN'), float('NaN'), float('NaN'), float('NaN'), float('NaN'), float('NaN'), float('NaN'), float('NaN')
    L = GFT.LaplacianComputeFromCoord(electrodeNumber,coordMat,gamma)
    eigenValues, U = GFT.EigenValuesVectorsCompute(L)
    eigenValues[0]=0
    Uh = U.conj().T



    if Varc:
        c = 0.001 * np.sum(eigenValues)

    
    #Create Hanning Window
    frameLength = len(window) # 0.1 s
    frameNumber = signalLength // int(frameLength * overlap) - 1


    #Create Frequency bins
    frequencyNumber = frameLength
    numberOfFrequncyInBins = 2

    #Compute Graph Fourier Transform
    graphFrequencyNumber = electrodeNumber
    ytilde = np.zeros((graphFrequencyNumber, signalLength))

    for t in range(signalLength):
        ytilde[:,t] = GFT.GFTCompute(Uh,egmMat[:,t])


    #===============Retrieve Ventricular activity================
    b = eigenValues - c   
    mu0 = 0
    mumax = np.abs(1/c)
    epsilon = 1e-4
    

    #Create Frequency and Uh1 for VA search
    frequencyNumber = frameLength
    frequency = 2
    exp = np.exp(-2j*np.pi*(frequency/frequencyNumber))
    Uh1 = Uh[0]

    hop = int(frameLength * overlap)
    Energy = []
    VAInFrame = []
    
    for tau in range(frameNumber):
        shift = tau * hop
        if VAD == 'VAD-2':
            Energy.append(np.mean(np.abs(ytilde[0,shift:shift+frameLength])))
        elif VAD == 'VAD-1':
            Energy.append(np.abs(OneFrequencySTFT(egmMat,window,exp,Uh1,shift)))
        else:
            return 'ERROR'

    if variable_E_lim :
        if E_limQuantile == 'Mean':
            E_lim = 2*np.mean(Energy)
        else:
            for k in range(50,100):
                if E_limQuantile == f"Percent{k}" :
                    E_lim = np.sort(Energy)[int((k/100)*frameNumber)]     

    VAInFrame = np.array(Energy) > E_lim

    mus= np.zeros(frameNumber)
    for tau in range(frameNumber):
        shift = tau*hop
        #Compute optimal mu for each frame
        if VAInFrame[tau]:
            constraint = 0
            for z in range(frameLength):
                constraint += np.sum(b*np.square(ytilde[:,shift+z]))
            if  constraint <= 0:
                mus[tau] = 0
            else:
                mus[tau] = LagrangianOptimizer.LagrangianMultiplierComputationByFrame(b,ytilde[:,shift:shift+frameLength],mu0,mumax,dmu,epsilon)

    # VA extraction
    vtilde = np.zeros_like(ytilde)  
    for t in range(signalLength):
        sum = np.zeros((electrodeNumber,electrodeNumber))
        sumWindow = 0
        
        for tau in range(frameNumber):
            k = int(t-tau*(1-overlap)*frameLength)
            if (0<=k) and (k<frameLength):
                w = window[k]
                if VAInFrame[tau]:
                    M = np.diag(1/((1-mus[tau] * c)*np.ones(len(eigenValues)) + mus[tau] * eigenValues))
                    sum += w*M
                sumWindow += w
        vtilde[:,t] = sum@(ytilde[:,t]/sumWindow)

    # AA extraction
    atilde = ytilde - vtilde


    #InvertTransform
    a = GFT.InvertGFTCompute(Uh,atilde)

    t2 = time.time()
    print("Time for whole computation = " + str(t2-t1) + " s")

    #NMSE/CC
    
    mat_fname = pjoin(data_dir, groundTruthFile)
    if groundTruthFile[-4:]=='.mat':
        aaMat = OpenData.OpenDataFromMatlab(mat_fname)
    if groundTruthFile[-4:]=='.npy':
        aaMat = np.load(mat_fname)
    
    nmse = metrics.NMSE(aaMat, a, electrodeNumber)
    print("nmse = " + str(nmse))
    cc = metrics.CC(aaMat, a,electrodeNumber)
    print("cross correlation = " + str(cc))
    
    return a, nmse, cc

def OneFrequencySTFT(y,w,exp,Uh1,shift):
    sum = np.zeros_like(y[:,0],complex)
    exp1 = exp**shift
    for i in range(len(w)):
        sum = sum + y[:,shift + i]*w[i]*exp1
        exp1 = exp1*exp
    return Uh1@sum
    