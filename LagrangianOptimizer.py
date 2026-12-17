# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theotim Barbier, laboratoire i3S, Université Côte d'Azur, CNRS

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize



def LagrangianMultiplierComputationByFrame(b,y,mu0,mumax,dmu,epsilon):
    # Optimisation function of the lagriangian mu for KKT condition (13-15).
    # parameter:
    #   b : vector containing the diagonal values of matrix B.
    #   y : GFT signal on the frame in sive K*T_M.
    #   mu0 : starting mu for grid search (usually 0)
    #   mumax : ending mu for grid search (usually 1/c)
    #   dmu : step for gridsearch
    #   epsilon : tolerance value to avoid the possible pole in mumax

    mus = np.arange(mu0,mumax-epsilon,dmu)
    value0 = oneTermConstraintCalculationByFrame(b,y,mu0)

    for mu in mus[1:]:
        value1 = oneTermConstraintCalculationByFrame(b,y,mu)
        if value0*value1 <= 0: 
            return mu0
        value0 = value1
        mu0 = mu 

    #plotConstraintFrame(b,y)
    
    print('Optimal Lagrangian not found')
    if value0 <=0 :
        return 0
    else:
        return mu0-dmu


def plotConstraintFrame(b,y,mus=np.arange(-10,50,0.05)):
    # Plot the constraint of equation (17) for different values of mu. Allow to manually check if the equation is realised (constraint = 0).
    # parameters:
    #   b : vector containing the diagonal values of matrix B.
    #   y : GFT signal on the Frame/frame in sive K*T_M.
    #   mus : values of mu for where constraint is calculated

    values = []
    for mu in mus:
        values.append(oneTermConstraintCalculationByFrame(b,y,mu))
    plt.figure()
    plt.plot(mus,values)
    plt.ylim((0,10))
    plt.show()

def oneTermConstraintCalculationByFrame(b,y,mu):
    # Calculate the constraint of equation (17) for one frame
    return np.sum((b*np.sum(np.square(np.abs(y)),axis=1))/(np.square(1+mu*b)))



