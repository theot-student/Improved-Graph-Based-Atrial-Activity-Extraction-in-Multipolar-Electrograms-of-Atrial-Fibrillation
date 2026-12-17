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
def main(optimalMu,alphas,betas, gamma=1, mu=0.07, c=0.14, dmu=0.1, E_lim=1.4155
         , variable_E_lim = False, Varc = False, E_limQuantile = 'Percent90', VAD = 'VAD-2', nbExp = 10, window = STFT.HanningWindow(100)
         , overlap=0.5, nbSegment = 10, correctVA = True):
    """
    Compute Monte Carlo experiment of SGAE/OSGAE (Algorithm 2 to 4) with the choice of ventricular activity detector (VAD-1 or 2), variable E_lim and c.
    parameter:
        optimalMu: boolean
            Whether or not using the optimisation step of mu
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
        nbExp: int
            Number of experiment by sample for Monte Carlo simulation
                nbSegment: int
            number of segment to split original signal
        correctVA: boolean
            Whether or not using the correct ventricular activity with the isoelectric line bring to 0
    """
    

    t1 = time.time()

    # Open AA file from matlab
    data_dir = pjoin("C:\\Users\\Rafael Costa\\Documents\\TheotimFolder\\GAE-master\\GAE-master")
    mat_fname = pjoin(data_dir, 'pureaa1.mat')
    pureaa = OpenData.OpenDataFromMatlab(mat_fname)

    # Open VA file from matlab
    mat_fname = pjoin(data_dir, 'pureva1.mat')
    if correctVA:
        pureva = np.load('purevaCorrected.npy')
    else:
        pureva = OpenData.OpenDataFromMatlab(mat_fname)
    
    signalLength = np.shape(pureaa)[1]
    electrodeNumber = np.shape(pureaa)[0]


    # Segment signals for Monte Carlo
    segmentLen= int(signalLength/nbSegment)
    aaSegmented = []
    vaSegmented = []
    for i in range(nbSegment):
        aaSegmented.append(pureaa[:,i*segmentLen:(i+1)*segmentLen])
        vaSegmented.append(pureva[:,i*segmentLen:(i+1)*segmentLen])

    # Open electrodes coordinates from coord matlab file
    data_dir = pjoin("C:\\Users\\Rafael Costa\\Documents\\TheotimFolder\\GAE-master\\GAE-master")
    mat_fname = pjoin(data_dir, 'coord.mat')
    coordMat = OpenData.OpenDataFromMatlab(mat_fname).astype(np.int64)

    #Compute graph Laplacian and eigenvalues
    L = GFT.LaplacianComputeFromCoord(electrodeNumber,coordMat,gamma)
    eigenValues, U = GFT.EigenValuesVectorsCompute(L)
    Uh = U.conj().T
    if Varc:
        c = 0.001 * np.sum(eigenValues)

    #Recover frame info
    frameLength = len(window) # 0.1 s
    frameNumber = segmentLen // int(frameLength * (1-overlap)) - 1
    if overlap == 0:
        frameNumber = segmentLen
    b = eigenValues - c   
    mu0 = 0
    mumax = np.abs(1/c)
    epsilon = 1e-10

    #Create Frequency and Uh1 for VA search
    frequencyNumber = frameLength
    frequency = 2
    exp = np.exp(-2j*np.pi*(frequency/frequencyNumber))
    Uh1 = Uh[0]


    #============Loop over monte carlo simulation===========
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

                        #Creation of the signal
                        noise = np.random.normal(size=np.shape(aaSegmented[i]))
                        y = aaSegmented[i] + alpha * vaSegmented[j] + beta * noise

                        #Graph Fourier transform
                        ytilde = np.zeros((graphFrequencyNumber, segmentLen))
                        for t in range(segmentLen):
                            ytilde[:,t] = GFT.GFTCompute(Uh,y[:,t])
                    
                        #Check for VA in each frame
                        hop = int(frameLength * (1-overlap))
                        Energy = []
                        VAInFrame = []
                        mus= np.ones(frameNumber)*mu

                        #Compute energy on each frame
                        for tau in range(frameNumber):
                            shift = tau * hop
                            if VAD == 'VAD-2':
                                Energy.append(np.mean(np.abs(ytilde[0,shift:shift+frameLength])))#
                            elif VAD == 'VAD-1':
                                Energy.append(np.abs(OneFrequencySTFT(y,window,exp,Uh1,shift)))#

                            #Use this loop for computin optimal Mu on each frame
                            if optimalMu:
                                constraint = 0
                                for z in range(frameLength):
                                    constraint += np.sum(b*np.square(ytilde[:,shift+z]))
                                if  constraint <= 0:
                                    mus[tau] = 0
                                else:
                                    mus[tau] = LagrangianOptimizer.LagrangianMultiplierComputationByFrame(b,ytilde[:,shift:shift+frameLength],mu0,mumax,dmu,epsilon)

                        #Compute the quantile if needed
                        if variable_E_lim :
                            if E_limQuantile == 'Mean':
                                E_lim = 2*np.mean(Energy)
                            else:
                                for k in range(50,100):
                                    if E_limQuantile == f"Percent{k}" :
                                        E_lim = np.sort(Energy)[int((k/100)*frameNumber)]

                        #VA detection
                        VAInFrame = np.array(Energy) > E_lim
                        
                        #Solve minimization problem for VA extraction
                        vtilde = np.zeros_like(ytilde)
                        for t in range(segmentLen):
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

                        #AA extraction
                        atilde = ytilde - vtilde

                        #Inverse Transform
                        a = GFT.InvertGFTCompute(Uh,atilde)

                        #Compute metrics
                        aaSegmentedNorm = (aaSegmented[i].T - np.mean(aaSegmented[i],axis=1)).T
                        aNorm = (a.T - np.mean(a,axis=1)).T
                        nmse[i1,i2,i,j,l] = metrics.NMSE(aaSegmentedNorm, aNorm, electrodeNumber)
                        cc[i1,i2,i,j,l] = metrics.CC(aaSegmented[i], a, electrodeNumber)
            i2+=1
        i1+=1
    

  
    #Save result

    fileName = ''
    if optimalMu:
        fileName += 'O'
    fileName += 'SGAE_' + VAD + '_'
    if not(optimalMu):
        fileName += 'mu={}_'.format(mu)
    if Varc:
        fileName += 'Varc_'
    else:
        fileName += 'c={}_'.format(c)
    if variable_E_lim:
        fileName += E_limQuantile
    else:
        fileName += 'E_lim={}_'.format(E_lim)
    fileName += 'Tm={}_'.format(frameLength)
    np.save('results/'+fileName +'MC_nmse',nmse)
    np.save('results/'+fileName +'MC_cc',cc)

    return a, nmse, cc

def OneFrequencySTFT(y,w,exp,Uh1,shift):
    sum = np.zeros_like(y[:,0],complex)
    for i in range(len(w)):
         sum = sum + y[:,shift + i]*w[i]*exp**(shift + i)
    return Uh1@sum
    