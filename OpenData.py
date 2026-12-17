# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theotim Barbier, laboratoire i3S, Université Côte d'Azur, CNRS

import scipy.io as sio

def OpenDataFromMatlab(mat_fname):
    mat_contents = sio.loadmat(mat_fname)
    return mat_contents[sorted(mat_contents.keys())[-1]]
