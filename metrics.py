# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theotim Barbier, laboratoire i3S, Université Côte d'Azur, CNRS

import numpy as np
epsilon =1e-10

def NMSE(realActivity, estimatedActivity, electrodeNumber):
    # Compute normalized mean square error (NMSE) between the real atrial activity (AA) and extracted AA of sizes K*T
    # parameter:
    #   realActivity : ground truth activity in pureaa1.mat file of size K*T.
    #   estimatedActivity : extracted AA from GAE/SGAE/OSGAE of size K*T.
    #   electrodeNumber : number of node K.
    squaredDiff = np.abs(realActivity - estimatedActivity)**2
    squaredAaMat = np.abs(realActivity)**2
    return np.sum(np.sum(squaredDiff,1)/np.sum(squaredAaMat,1),0) / electrodeNumber

def CC(realActivity, estimatedActivity, electrodeNumber):
    #Compute cross correlation (CC) between the real AA and extracted AA of sizes K*T
    # parameter:
    #   realActivity : ground truth activity in pureaa1.mat file of size K*T.
    #   estimatedActivity : extracted AA from GAE/SGAE/OSGAE of size K*T.
    #   electrodeNumber : number of node K.
    aMean = np.mean(estimatedActivity,1,keepdims=True)
    aaMatMean = np.mean(realActivity, 1,keepdims=True)
    meanDiffSquaredA = (estimatedActivity - aMean)**2
    meanDiffSquaredAaMat = (realActivity - aaMatMean)**2
    return np.sum(np.sum((realActivity - aaMatMean)*(estimatedActivity - aMean),1)/(np.sqrt(np.sum(meanDiffSquaredAaMat,1))*np.sqrt(np.sum(meanDiffSquaredA,1))),0) /electrodeNumber

def VR(estimatedActivity, QRSintervals, electrodeNumber):
    #Compute ventricular residue from extracted AA in the VA region defined in QRS intervals.
    # parameter:
    #   estimatedActivity : extracted AA from GAE/SGAE/OSGAE of size K*T.
    #   QRSintervals : interval of VA region in the form of array of tuple Q*2.
    #   electrodeNumber : number of node K.
    result = 0
    T = len(estimatedActivity[0])
    for n in range(electrodeNumber):
        resultN = 0
        for interval in QRSintervals:
            if interval[0]!= interval[1]:
                sum = np.sum(np.square(estimatedActivity[n,interval[0]:interval[1]]))
                max = np.max(np.abs(estimatedActivity[n,interval[0]:interval[1]]))    
            else:
                sum = np.abs(np.square(estimatedActivity[n,interval[0]]))
                max = np.abs(estimatedActivity[n,interval[0]])
            resultN += max * np.sqrt(sum)
        result += resultN/ (np.sqrt(np.sum(np.square(estimatedActivity[n]))/T)) 
    return result/(electrodeNumber*len(QRSintervals))


def VDR(egms, estimatedActivity, QRSintervals, electrodeNumber):
    #Compute ventricular depolarization reduction from extracted AA in the VA region defined in QRS intervals.
    # parameter:
    #   egms : array of measured egm in size K*T.
    #   estimatedActivity : extracted AA from GAE/SGAE/OSGAE of size K*T.
    #   QRSintervals : interval of VA region in the form of array of tuple Q*2.
    #   electrodeNumber : number of node K.
    result = 0
    
    T = len(estimatedActivity[0])
    for n in range(electrodeNumber):
        resultN = 0
        for interval in QRSintervals:
            if interval[0]!= interval[1]:
                peak = interval[0] + np.argmax(np.abs(egms[n,interval[0]:interval[1]]))
                resultN += 10*np.log10(np.abs(egms[n,peak])/(np.abs(estimatedActivity[n,peak])+epsilon))
            else:
                resultN += 10*np.log10(np.abs(egms[n,interval[0]])/(np.abs(estimatedActivity[n,interval[0]])+epsilon))
            
        result += resultN/len(QRSintervals)
    return result/electrodeNumber

def similarity(egms, estimatedActivity, AAintervals, electrodeNumber):
    result = 0

    for n in range(electrodeNumber):
        sum= 0
        for interval in AAintervals:
            if interval[1]-interval[0]<2:
                continue
            c = np.cov(egms[n,interval[0]:interval[1]],estimatedActivity[n,interval[0]:interval[1]])
            sum += c[0,1]/(np.sqrt(c[0,0])*np.sqrt(c[1,1]))
        result += sum/len(AAintervals)
    result = result/electrodeNumber
    return result

