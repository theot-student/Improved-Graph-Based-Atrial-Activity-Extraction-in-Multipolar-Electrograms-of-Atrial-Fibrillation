# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theotim Barbier, laboratoire i3S, Université Côte d'Azur, CNRS

import numpy as np
#Module for GFT computation.

def LaplacianComputeFromCoord(N,coordMat,alpha):
    # Computation of the Laplacian matrix from coordinate matrix of the nodes.
    # Use invert of the distance time alpha to compute weights.
    # parameters: 
    #   N : node number (electrodes)
    #   coordMat : matrix containing 2D coordinates of each node
    #   alpha : parameter for weighting

    L = np.zeros((N, N))
    for i in range(N):
        for j in range(i):
            d = np.linalg.norm(coordMat[i]-coordMat[j])
            if  d < 1.5:
                L[i,j] = -alpha/d
                L[j,i] = -alpha/d
            else:
                L[i,j] = 0
                L[j,i] = 0
    for i in range(N):
        L[i,i]= -np.sum(L[i,:])
    return L


def LaplacianComputeFromCoord3D(N,coordMat,alpha):
    # Computation of the Laplacian matrix from coordinate matrix of the nodes.
    # Use invert of the distance time alpha to compute weights.
    L = np.zeros((N, N))
    for i in range(N):
        for j in range(i):
            d = np.linalg.norm(coordMat[i]-coordMat[j])
            if d == 0:
                L[i,j] = 100
                L[j,i] = 100
                continue
            L[i,j] = -alpha/d
            L[j,i] = -alpha/d
            
    for i in range(N):
        L[i,i]= -np.sum(L[i,:])
    return L


def EigenValuesVectorsCompute(L):
    # Compute eigenvectors and eigenvalues of Laplacian matrix with numpy function eigh().
    return np.linalg.eigh(L)

def GFTCompute(Uh,x):
    # Compute GFT of signal x with transposed eigenvector matrix Uh. Signal x can be a single sample vector x(t) or a matrix of temporal graph signal x in R^(K*T).
    return Uh@x

def InvertGFTCompute(Uh,x):
    # Compute inverse GFT of signal x with transposed eigenvector matrix Uh.
    return np.transpose(Uh)@x