# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theotim Barbier, laboratoire i3S, Université Côte d'Azur, CNRS

import OpenData
import STFT
import GFT
from os.path import join as pjoin
import numpy as np
import metrics

def main(alphas,betas, gamma=1, mu=0.07, c=0.14, E_lim1=30, window = STFT.HanningWindow(100), overlap=0.5, nbExp=10, nbSegment=10, correctVA=True):
    """
    Compute Monte Carlo experiment of GAE (Algorithm 1).
    parameter:
        alphas: np.array
            Array containing values for alphas computed from Atrial Ventricular power ratio (AVR) for the monte Carlo experiments
        betas: np.array
            Array containing values for betas computed from signal to noise ratio (SNR) for the MC experiments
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
        nbExp: int
            Number of experiment by sample for Monte Carlo simulation
        nbSegment: int
            number of segment to split original signal
        correctVA: boolean
            Whether or not using the correct ventricular activity with the isoelectric line bring to 0
    """

    # Open atrial activity from matlab
    data_dir = pjoin("C:\\Users\\Rafael Costa\\Documents\\TheotimFolder\\GAE-master\\GAE-master")
    mat_fname = pjoin(data_dir, 'pureaa1.mat')
    pureaa = OpenData.OpenDataFromMatlab(mat_fname)

    # Open ventricular activity from matlab
    mat_fname = pjoin(data_dir, 'pureva1.mat')
    if correctVA:
        pureva = np.load('purevaCorrected.npy')
    else:
        pureva = OpenData.OpenDataFromMatlab(mat_fname)
    
    signalLength = np.shape(pureaa)[1]
    electrodeNumber = np.shape(pureaa)[0]

    #Segment signals for MC simulations

    segmentLen= int(signalLength/nbSegment)
    aaSegmented = []
    vaSegmented = []
    for i in range(nbSegment):
        aaSegmented.append(pureaa[:,i*segmentLen:(i+1)*segmentLen])
        vaSegmented.append(pureva[:,i*segmentLen:(i+1)*segmentLen])

    signalLength = np.shape(pureaa)[1]
    electrodeNumber = np.shape(pureaa)[0]
    
    # Open electrodes coordinates from coord matlab file
    data_dir = pjoin("C:\\Users\\Rafael Costa\\Documents\\TheotimFolder\\GAE-master\\GAE-master")
    mat_fname = pjoin(data_dir, 'coord.mat')
    coordMat = OpenData.OpenDataFromMatlab(mat_fname).astype(np.int64)

    # Create Hanning Window
    frameLength = len(window) # 0.1 s
    frameNumber = segmentLen // int(frameLength * overlap) - 1

    # Create Frequency bins
    frequencyNumber = frameLength
    numberOfFrequncyInBins = 2


    # Compute graph laplacien and eigenvalues
    L = GFT.LaplacianComputeFromCoord(electrodeNumber,coordMat,gamma)
    eigenValues, U = GFT.EigenValuesVectorsCompute(L)
    Uh = U.conj().T
  
    b = eigenValues - c 
    mu0 = -0.2
    mumax = 1/c
    epsilon = 1e-4
    dmu = 0.1

    #===========Loop for Monte Carlo simulations===========
    graphFrequencyNumber = electrodeNumber
    nmse = np.zeros((len(alphas),len(betas),nbSegment,nbSegment,nbExp))
    cc = np.zeros((len(alphas),len(betas),nbSegment,nbSegment,nbExp))
    i1=0
    for alpha in alphas:
        i2=0
        for beta in betas:
            for i in range(nbSegment): #loop over AA segment
                for j in range(nbSegment): #loop over VA segment
                    for l in range(nbExp):
                        # Create signal from segment
                        noise = np.random.normal(size=np.shape(aaSegmented[i]))
                        y = aaSegmented[i] + alpha * vaSegmented[j] + beta * noise

                        # STFT of the signal
                        yhat = np.zeros((electrodeNumber,frameNumber,frequencyNumber), np.complex64)
                        for k in range(electrodeNumber):
                            yhat[k] = STFT.STFTComputeUsingFFT(y[k,:],frameNumber,window,overlap)

                        # GFT of the STFT
                        ytilde = np.zeros((graphFrequencyNumber, frameNumber, frequencyNumber), np.complex64)
                        for tau in range(frameNumber):
                            for f in range(frequencyNumber):
                                ytilde[:,tau,f] = GFT.GFTCompute(Uh, yhat[:,tau,f])
                        
                        # Solve minimization problem for VA extraction
                        vtilde = np.zeros_like(ytilde)
                        M = np.diag(1/((1-mu * c)*np.ones(len(eigenValues)) + mu * eigenValues))
                        for tau in range(frameNumber):
                            if np.abs(ytilde[0,tau,2]) > E_lim1:
                                for f in range(frequencyNumber):
                                    vtilde[:,tau,f] = M@ytilde[:,tau,f]

                        # AA extraction
                        atilde = ytilde - vtilde
                        
                        # Inverse transform
                        ahat = np.zeros((graphFrequencyNumber, frameNumber, frequencyNumber), np.complex64)
                        for tau in range(frameNumber):
                            for f in range(frequencyNumber):
                                ahat[:,tau,f] = GFT.InvertGFTCompute(Uh, atilde[:,tau,f])

                        a = np.zeros((electrodeNumber,segmentLen), float)
                        for k in range(electrodeNumber):
                            a[k] = STFT.ISTFTComputeUsingFFT(ahat[k,:,:],window,overlap)


                        #Compute metrics
                        aaSegmentedNorm = (aaSegmented[i].T - np.mean(aaSegmented[i],axis=1)).T
                        aNorm = (a.T - np.mean(a,axis=1)).T                        
                        nmse[i1,i2,i,j,l] = metrics.NMSE(aaSegmentedNorm, aNorm, electrodeNumber)
                        cc[i1,i2,i,j,l] = metrics.CC(aaSegmented[i], a, electrodeNumber)
            i2+=1
        i1+=1
    

    #Plot
    np.save('results/GAE_c={}_mu={}_thresh={}_nmse_MC'.format(c,mu,E_lim1),nmse)
    np.save('results/GAE_c={}_mu={}_thresh={}_cc_MC'.format(c,mu,E_lim1),cc) 
    

    return a, nmse, cc