import time
import numpy as np
import matplotlib.pyplot as plt
import scipy
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d import Axes3D
from scipy.special import jv
from scipy.special import hankel1
from scipy.special import jn_zeros
from scipy.signal import argrelextrema
from scipy.sparse.linalg import eigsh
from numpy.linalg import norm
from numpy.random import *
from scipy.spatial.transform import Rotation

rng = default_rng(None)

from mayavi import mlab
import vtk

from base_functions import *

###########################################################################
##    Plotting functions        RUN WITH PYTHON3
###########################################################################

def plot_domain_mayavi(c, param, rot_angles, png_file_name):
        
    domain = Domain(c,param)
    domain.rescale_domain()
    domain.set_theta_phi_col(theta_init=None, phi_init=None, do_node_repel=param.do_node_repel, node_repel_n_max_iter=domain.param.node_repel_n_max_iter)
    domain.set_domain_variables()         # set collocation and source points
    domain.compute_center_of_mass()

    N=51
    theta, phi = np.linspace(0, np.pi, N), np.linspace(0, 2 * np.pi, N)
    
    [theta,phi] = np.meshgrid(theta, phi)
    theta_long = np.reshape(theta, (N**2, ) ) 
    phi_long = np.reshape(phi, (N**2, ) )
    
    surface_xyz = domain.gamma_xyz(theta_long, phi_long)

    _, p_axes = domain.compute_inertia_principal_axes()         #compute principal axes of domain
    
    print(p_axes)
    print(domain.CoM[:,0])
    
    dz = domain.gamma_xyz(np.array([0.0]), np.array([0.0])) - domain.gamma_xyz(np.array([np.pi]), np.array([0.0])) 
    
    print("dist z_axis: " + str( dz ))

    surface_xyz_x = surface_xyz[0,:]- domain.CoM[0,0]    # center shape
    surface_xyz_y = surface_xyz[1,:]- domain.CoM[1,0]
    surface_xyz_z = surface_xyz[2,:]- domain.CoM[2,0]
        
    surface_xyz = np.dot(np.linalg.inv(p_axes),surface_xyz)     # rotate surface
    p_axes = np.dot(np.linalg.inv(p_axes),p_axes)               # rotate p_axes
    
    surface_xyz[[0, 2]] = surface_xyz[[2, 0]]       # flip rows so that z-axis points up
    p_axes[[0, 2]] = p_axes[[2, 0]]
    
    
    surface_x = np.reshape(surface_xyz[0,:], (N,N)) #- domain.CoM[0,0]       # exchange surface_xyz[0,:],surface_xyz[1,:],surface_xyz[2,:] here
    surface_y = np.reshape(surface_xyz[1,:], (N,N)) #- domain.CoM[1,0]       # for rotation around different axis
    surface_z = np.reshape(surface_xyz[2,:], (N,N)) #- domain.CoM[2,0]
    
    surface_x = scipy.ndimage.zoom(surface_x, 3.0)  # upscale shape
    surface_y = scipy.ndimage.zoom(surface_y, 3.0)
    surface_z = scipy.ndimage.zoom(surface_z, 3.0)

    # plot surface 
    fig = mlab.figure(bgcolor=(1,1,1), fgcolor=None, size=(400, 400))
    s = mlab.mesh(surface_x, surface_y, surface_z, color = (50/255.0,150/255.0,1.0)) #  color = (30/255.0,60/255.0,180/255.0))
    #mlab.gcf().scene.parallel_projection = True

    # generate coordinates of lines through (0,0,0) and in direction of principal axes
    dd = 1.8
    t = np.linspace(-dd,dd,3)
    p_axes_lines_x = np.outer(p_axes[0,:].T,t)
    p_axes_lines_y = np.outer(p_axes[1,:].T,t)
    p_axes_lines_z = np.outer(p_axes[2,:].T,t)

    # plot all 3 lines corresp. to principal axes
    for k in range(1,3):
        mlab.plot3d(p_axes_lines_x[k,:],p_axes_lines_y[k,:],p_axes_lines_z[k,:],tube_radius=0.01,color=(0,0,0))
    mlab.plot3d(p_axes_lines_x[0,:],p_axes_lines_y[0,:],p_axes_lines_z[0,:],tube_radius=0.01,color=(1,0,0))
    
    if png_file_name is not None:
        mlab.view(azimuth=0.0, elevation=0.0, distance=18.0)          # small angled side views
        
        #mlab.gcf().scene.camera.roll(90)
        mlab.gcf().scene.isometric_view()
        mlab.gcf().scene.parallel_projection = True
        mlab.gcf().scene.camera.zoom(1.7)
        mlab.savefig(png_file_name)
    
    
    
    mlab.show()
    
    # compute and plot intersection points with plane orth. to one principal axis
    N_sample = 500
    #xyz_sample, xyz_sample_projection = compute_intersection_with_plane(domain, N_sample, 200, p_axes, 1)
    #mlab.points3d(xyz_sample[0,:],xyz_sample[1,:],xyz_sample[2,:])

    # and plot the resulting projected shape of the intersection with plane
    plt.plot(xyz_sample_projection[0,:],xyz_sample_projection[1,:],'r')
    plt.axis('square')
    plt.xlim(-1,1)
    plt.ylim(-1,1)
    plt.grid(True)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.show()

    


