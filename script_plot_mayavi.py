import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from base_functions import *
from plot_functions_mayavi import *

# initialize Parameters
param = Parameters()

c_in = read_from_file("./min/lambda1/lambda1B20.0_c.txt", -1) #

# plot domain
plot_domain_mayavi(c_in, param, [0.0], None) 



