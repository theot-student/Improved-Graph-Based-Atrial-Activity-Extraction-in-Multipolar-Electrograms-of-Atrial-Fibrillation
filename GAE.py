# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theotim Barbier, laboratoire i3S, Université Côte d'Azur, CNRS

import time
import OpenData
import STFT
import GFT
from os.path import join as pjoin
import numpy as np
from scipy.signal import stft
import metrics
from PanTompkins import Pan_Tompkins_QRS
def main(gamma=1, mu=0.07, c=0.14, E_lim1=30, window = STFT.HanningWindow(100), overlap=0.5
         , dir="", signalFile='egm1.mat', coordFile='coord.mat', groundTruthFile='pureaa1.mat'):
    """
    Compute GAE (Algorithm 1) algorithm from Sun, M., Isufi, E., de Groot, N. M., & Hendriks, R. C. (2020). Graph-time spectral analysis for atrial fibrillation. Biomedical Signal Processing and Control, 59, 101915.
    parameter:
        gamma: float
            Float used for computing the distance weights in the Laplacian graph
        mu: float
            Lagrangian optimizer for minimization problem solving
        c: float
            Constraint constant of the minimization problem
        E_lim1: float
            E_lim1 use to check if the frame contain Ventricular activity. ytilde(0,tau,2) > E_lim1 => VA
        window: array
            Window used for computing STFT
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

    #Open Egm file from matlab
    data_dir = pjoin(dir)
    mat_fname = pjoin(data_dir, signalFile)
    if signalFile[-4:]=='.mat':
        egmMat = OpenData.OpenDataFromMatlab(mat_fname)
    if signalFile[-4:]=='.npy':
        egmMat = np.load(mat_fname)

    signalLength = np.shape(egmMat)[1]
    electrodeNumber = np.shape(egmMat)[0]

    #Open electrodes coordinates from coord matlab file
    mat_fname = pjoin(data_dir, coordFile)
    if coordFile[-4:]=='.mat':
        coordMat = OpenData.OpenDataFromMatlab(mat_fname).astype(np.int64)
    if coordFile[-4:]=='.npy':
        coordMat = np.load(mat_fname).astype(np.int64)


    #===============Transforms==================
    #Window
    frameLength = len(window) # 0.1 s
    frameNumber = signalLength // int(frameLength * overlap) - 1


    #Create Frequency bins
    frequencyNumber = frameLength
    numberOfFrequncyInBins = 2
    frequencyArray = np.zeros(frequencyNumber, np.int64)
    for i in range(frequencyNumber):
        frequencyArray[i] = int(numberOfFrequncyInBins*(i+1))


    #Apply STFT on the signal at each electrode
    yhat = np.zeros((electrodeNumber,frameNumber,frequencyNumber), np.complex64)
    for i in range(electrodeNumber):
        yhat[i] = STFT.STFTComputeUsingFFT(egmMat[i,:],frameNumber,window,overlap)


    #Compute graph laplacien and eigenvalues
    L = GFT.LaplacianComputeFromCoord(electrodeNumber,coordMat,gamma)
    eigenValues, U = GFT.EigenValuesVectorsCompute(L)

    Uh = U.conj().T


    #Compute Graph Fourier Transform on each frame and frequency
    graphFrequencyNumber = electrodeNumber
    ytilde = np.zeros((graphFrequencyNumber, frameNumber, frequencyNumber), np.complex64)
    for tau in range(frameNumber):
        for f in range(frequencyNumber):
            ytilde[:,tau,f] = GFT.GFTCompute(Uh, yhat[:,tau,f])

    t2 = time.time()
    print("time for both transform = "+ str(t2-t1) + " s")


    #===============Ventricular activity extraction================
    b = eigenValues - c   
    mu0 = 0
    mumax = np.abs(1/c)
    epsilon = 1e-4
    
    vtilde = np.zeros_like(ytilde)
    # Computation of A is outside the loops (which is not the case in original GAE)
    A = np.diag(1/((1-mu * c)*np.ones(len(eigenValues)) + mu * eigenValues))
    for tau in range(frameNumber):
        # Ventricular activity detection VAD-1 equation (6)
        if np.abs(ytilde[0,tau,2]) > E_lim1: 
            for f in range(frequencyNumber):
                # Extraction by multiplying by A
                vtilde[:,tau,f] = A@ytilde[:,tau,f]

    # Atrial activity extraction
    atilde = ytilde - vtilde

    #============Invert Transforms==============
    #Invert GFT transform
    ahat = np.zeros((graphFrequencyNumber, frameNumber, frequencyNumber), np.complex64)
    for tau in range(frameNumber):
        for f in range(frequencyNumber):
            ahat[:,tau,f] = GFT.InvertGFTCompute(Uh, atilde[:,tau,f])

    #Invert STFT transform
    a = np.zeros((electrodeNumber,signalLength), float)
    for i in range(electrodeNumber):
        a[i] = STFT.ISTFTComputeUsingFFT(ahat[i,:,:],window,overlap)
    

    t3 = time.time()
    print("time for whole computation = "+ str(t3-t1) + " s")

    #Print metrics
    mat_fname = pjoin(data_dir, groundTruthFile)
    if groundTruthFile[-4:]=='.mat':
        aaMat = OpenData.OpenDataFromMatlab(mat_fname)
    nmse = metrics.NMSE(aaMat, a, electrodeNumber)
    print("nmse = " + str(nmse))
    cc = metrics.CC(aaMat, a,electrodeNumber)
    print("cross correlation = " + str(cc))
    
    return a, nmse, cc