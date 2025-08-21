import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from base_functions import *



param = Parameters()
c_in = np.zeros((1,param.len_c))

c_in[0,0:10] = np.array([2.0*np.sqrt(np.pi),  0.0,  0.0, 0.0, 0.05, -0.05, 0.05, 0.01, -0.07, 0.01])     # manual setting of an arbitrary non-spherical, non-cylindrical domain

#c_in = read_from_file("./min/lambda1/rot_lambda1B20.0_c.txt", 0)      # use instead to read in coefficients from a file

gradient_descent_optimization(c_in,Domain,param)


