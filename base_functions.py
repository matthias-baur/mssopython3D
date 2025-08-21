import time
import numpy as np
import matplotlib.pyplot as plt
import scipy
from mpl_toolkits.mplot3d import Axes3D
from scipy.special import jv
from scipy.special import hankel1
from scipy.special import jn_zeros
from scipy.special import sph_harm
from scipy.special import lpmv
from scipy.signal import argrelmax
from scipy.sparse.linalg import eigsh
from scipy.sparse.linalg import eigs
from scipy.linalg import svdvals
from numpy.linalg import eig
from numpy.linalg import norm
from numpy.random import *
from numpy.polynomial.legendre import leggauss
from pygsl.testing.sf import hyperg_1F1
from pygsl.testing.sf import bessel_Jn

debug = 0       # for more output and plots

###########################################################################
##    Base functions for optimization
###########################################################################

# Define Parameters class
# stores all global parameters
class Parameters:
    def __init__(self): #, n_, sum_length_, interval_end_, len_c_, N_col_, dt_col_, p_beta_, eps_, n_steps_, max_steps_, beta_opt_, beta_rel_, mult_tol_):
        self.operator = "MDL-MPS"       # choose operator for optimization:   
                                        # DL         -    Dirichlet Laplacian via MFS
                                        # DL-MPS     -    Dirichlet via MPS
                                        # DL-MPSrot  -    Dirichlet Laplacian via MPS for rot. sym. domains and only lambda_1
                                        # MDL        -    Magnetic Dirichlet Laplacian via MFS
                                        # MDL-MPS    -    Magnetic Dirichlet Laplacian via MPS
                                        # MDL-MPSrot -    Magnetic Dirichlet Laplacian via MPS for rot. sym. domains and only lambda_1
                                        

        # Define sum that is used as objective function J:
        # J(lambda_1,...,lambda_n) = lambda_{n-sum_length+1} + ... + lambda_n
        self.n = 1;                    # index of largest eigenvalue involved
        self.sum_length = 1;            # length of sum
        self.sum_weight = self.n*[1.0]        # weight of eigenvalues, lowest to highest, no of weights = sum_length
        self.p0 = 1                    # l^p0 norm which is applied to sum

        self.V0 = 1.0
        self.B0 = 20.0                  # magnetic field strength    

        self.interval_start = 25.511 #
        self.interval_end   = 36.012 #      # upper limit for eigenfrequencies (choose slightly 
                                                # larger than sqrt(lambda_n) of initial domain for gradient descent)
                                                # needs to be larger than sqrt(4*pi*n)
        self.Nk = 30*self.n                   # no. of logdetA evals
        self.n_Iter_fine_min = 0               # min number of finer mesh sing1A turns, 0 for gradient descent, 1 for genetic algorithm
        self.n_V_current = self.sum_length          # save how many eigenvalues were used for gradient in last iteration
        
        # point parameters
        self.N_interior = 200
        self.N_col_target = 1000 
        self.N_col = self.N_col_target
        self.N_p_source = self.N_col_target
        # self.n_slices = 34
        # self.n_slices_p_source = 24
        self.p_beta = 0.1;             # displacement distance for MFS eigenfunction source points
                                        # along normals, corresponds to \delta_y in the report
                                        # recommendations: 
                                        # genetic algorithm     p_beta <= 0.3;
                                        # gradient descent      p_beta = 0.2
        
        

        # node repel parameters
        self.node_repel_p = 3                # exponent of pair potential
        self.node_repel_n_max_iter = 100     # max number of iterations in BGFS
        self.do_node_repel =  False          # do node repel algorithm?
        

        if self.operator[-3:] == "rot":
            # for rotationally symmetric domains ( only m=0 )
            self.L_max = 60;  
            self.len_c = self.L_max+1
            self.l = np.zeros( (self.len_c,) )   # array of l index associated to c
            self.m = np.zeros( (self.len_c,) )   # array of m index associated to c 
            for l_ in range(self.len_c):
                self.l[l_] = l_
            
            # MPS basis set parameters
            self.L = 10
            self.P = 60
            self.dp_E = lambda E_: 10*( np.sqrt(E_)/(self.P+1) )      # Choice for dp, p frequency spacing
                
        else:
            # for general domains
            self.L_max = 10;                             # max l spherical harmonics cofficients
            self.len_c = (self.L_max+1)**2
            self.l = np.zeros( (self.len_c,) )   # array of l index associated to c
            self.m = np.zeros( (self.len_c,) )   # array of m index associated to c 
            for l_ in range(self.L_max+1):
                for m_ in range(2*l_+1):
                    self.l[l_**2+m_] = l_
                    self.m[l_**2+m_] = m_-l_
            
            # MPS basis set parameters
            self.L = 10
            self.P = 8
            self.dp_E = lambda E_: ( np.sqrt(E_)/(self.P+1) )      # Choice for dp, p frequency spacing
        
        # Set basic parameters for surface integration (volume, Hadamard)
        self.N_phi_int  = 2**8                  # number of integration points in one dimension 
        self.dphi_int = 2*np.pi/self.N_phi_int         # equidistant step width of angular parameter phi
        self.phi_int = np.linspace(0,(2*np.pi-self.dphi_int),self.N_phi_int)

        self.N_theta_int = 2**7                       # gauss legendre samples points and weights
        samples, weights = leggauss(self.N_theta_int)       
        self.theta_int = np.arccos(samples)
        self.theta_weights_int = weights       

        self.N_int = self.N_phi_int * self.N_theta_int  # total number of sample points
        

        # gradient descent parameters
        self.eps = 10**(-5);            # termination condition: exit gradient descent loop 
                                        # if J changes less than eps in one step
        self.n_steps = 0;               # counter for steps in gradient descent loop
        self.max_steps = 300;           # number of steps after which loop is terminated
        self.beta_max = 10**(-2);              # gradient step width maximum
        self.beta_mult_phase_gradadd = 10**(-3);
        self.beta_mult_phase_gradopt = 10**(-3);
        self.beta_rel = 0.04;           # gradient step relative accuracy
        self.mult_tol = 0.5;            # multiplicity tolerance for n-th eigenvalue, 
                                        # all eigenvalues in [lambda_n-mult_tol , lambda_n] 
                                        # are interpreted as one eigenvalue with multiplicity > 1,
                                        # so far only relevant when sum_length = 1

        # set parameters for genetic algorithm
        self.N_best = 20;                    # no. of fittest domains to keep in each step
        self.N_rand = 20;                    # no. of newly added random domains in each step
        self.N_pop  = 200;                   # population size
        self.N_iter = 10;                    # number of iterations
        
        if self.p0 == 1:
            p_string = ""
        else: 
            p_string = "p" + str(self.p0)
        if self.sum_length == 1:
            self.file_out_name = "lambda" + str(self.n) + p_string + "B" + str(self.B0)   
        else:
            self.file_out_name = "sum" + str(self.n) + p_string + "B" + str(self.B0)
        
        if self.operator[-3:] == "rot":
            self.file_out_name = "rot_" + self.file_out_name 
        
        self.file_out_name_ga = "ga_" + self.file_out_name
        self.file_out_name_r = "r_" + self.file_out_name
        


        # set parameters for random optimization algorithm
        self.dev_max = 0.01

        if not(self.operator == "DL" or self.operator == "DL-MPS" or self.operator == "DL-MPSrot" or self.operator == "MDL-MPS" or self.operator == "MDL-MPSrot"):
            print("Error: invalid operator type")
            exit()
        if self.operator == "MDL":
            print("Error: not yet implemented")
            exit()
            
        # choose MPS basis fct. type depending on operator
        if self.operator == "DL-MPS" or self.operator == "DL-MPSrot": 
            self.psi = psi_DL
            self.dpsi_dr = dpsi_DL_dr
            self.dpsi_dphi = dpsi_DL_dphi
            self.dpsi_dz = dpsi_DL_dz
        elif self.operator == "MDL-MPS" or self.operator == "MDL-MPSrot": 
            self.psi = lambda r_xy,phi,z,l,p,lam: psi_MDL(r_xy,phi,z,l,p,lam,self.B0)
            self.dpsi_dr = lambda r_xy,phi,z,l,p,lam: dpsi_MDL_dr(r_xy,phi,z,l,p,lam,self.B0)
            self.dpsi_dphi = lambda r_xy,phi,z,l,p,lam: dpsi_MDL_dphi(r_xy,phi,z,l,p,lam,self.B0)
            self.dpsi_dz = lambda r_xy,phi,z,l,p,lam: dpsi_MDL_dz(r_xy,phi,z,l,p,lam,self.B0)
        
        self.verbose = 1
        
    def set_sum_length(self, new_sum_length):
        self.sum_length = new_sum_length
                                  
# Define domain class
# computes important variables that describe the domain: variable radius and its derivative,
# collocation points, normal vectors, source points, area and center of mass
class Domain:
    def __init__(self,c_,param_): 
        self.param = param_
        self.c = c_
        self.r_col = np.zeros((1,))
        self.Theta_col = np.zeros((1,))
        self.Phi_col = np.zeros((1,))
        self.Gamma_col = np.zeros((3,1))
        self.Normal_temp = np.zeros((3,1))
        self.Normal_norm = np.zeros((1,1))
        self.Normal_col = np.zeros((3,1))
        self.p_source = np.zeros((3,1))

        # compute area
        # integrate r**3/3 over surface
        f = lambda theta,phi: self.r(theta,phi)**3/3.0
        self.V_Gamma_init = self.integrate_over_surface(f)
        self.V_Gamma      = self.V_Gamma_init
        self.CoM = np.zeros((3,1))

        print("initial volume: " + str(self.V_Gamma))

    def rescale_domain(self):
        self.c = self.c/np.power(self.V_Gamma,1/3.0)* np.power(self.param.V0,1/3.0) 
        self.r_col = self.r(self.Theta_col,self.Phi_col)
        
        # recompute volume
        #f = lambda theta,phi: self.r(theta,phi)**3/3.0
        #self.V_Gamma = self.integrate_over_surface(f)
        #print(self.V_Gamma)
        self.V_Gamma = 1.0
        #self.CoM = 1.0/(3*self.V_Gamma)*np.array([np.sum(self.param.dt_col*np.cos(np.linspace(0,(2*np.pi-self.param.dt_col[0]),self.param.N_col)[np.newaxis])*self.r(np.linspace(0,(2*np.pi-self.param.dt_col[0]),self.param.N_col)[np.newaxis])**3), np.sum(self.param.dt_col*np.sin(np.linspace(0,(2*np.pi-self.param.dt_col[0]),self.param.N_col)[np.newaxis])*self.r(np.linspace(0,(2*np.pi-self.param.dt_col[0]),self.param.N_col)[np.newaxis])**3)]);        

    def compute_center_of_mass(self):
        f = lambda theta,phi: self.r(theta,phi)**4 * np.sin(theta) * np.cos(phi)
        self.CoM[0,0] = 1.0/(4*self.V_Gamma)*self.integrate_over_surface(f)
        f = lambda theta,phi: self.r(theta,phi)**4 * np.sin(theta) * np.sin(phi)
        self.CoM[1,0] = 1.0/(4*self.V_Gamma)*self.integrate_over_surface(f)
        f = lambda theta,phi: self.r(theta,phi)**4 * np.cos(theta)
        self.CoM[2,0] = 1.0/(4*self.V_Gamma)*self.integrate_over_surface(f)

    def compute_inertia_principal_axes(self):
        I = np.zeros((3,3))     # inertia tensor

        # compute tensor elements
        f = lambda theta,phi: (self.r(theta,phi)**5/5.0) * (np.sin(theta)**2 * np.sin(phi)**2 + np.cos(theta)**2 )
        I[0,0] = self.integrate_over_surface(f)

        f = lambda theta,phi: (self.r(theta,phi)**5/5.0) * (np.sin(theta)**2 * np.cos(phi)**2 + np.cos(theta)**2 )
        I[1,1] = self.integrate_over_surface(f)

        f = lambda theta,phi: (self.r(theta,phi)**5/5.0) * (np.sin(theta)**2 )
        I[2,2] = self.integrate_over_surface(f)

        f = lambda theta,phi: - (self.r(theta,phi)**5/5.0) * (np.sin(theta)**2 * np.cos(phi) * np.sin(phi))
        I[0,1] = self.integrate_over_surface(f)
        I[1,0] = I[0,1]

        f = lambda theta,phi: - (self.r(theta,phi)**5/5.0) * (np.sin(theta) * np.cos(theta) * np.cos(phi))
        I[0,2] = self.integrate_over_surface(f)
        I[2,0] = I[0,2]

        f = lambda theta,phi: - (self.r(theta,phi)**5/5.0) * (np.sin(theta) * np.cos(theta) * np.sin(phi))
        I[1,2] = self.integrate_over_surface(f)
        I[2,1] = I[1,2]

        # shift to center of mass
        CoM_matrix = np.zeros((3,3))
        CoM_matrix[0,1] = - self.CoM[2,0]
        CoM_matrix[1,0] =   self.CoM[2,0]
        CoM_matrix[0,2] =   self.CoM[1,0]
        CoM_matrix[2,0] = - self.CoM[1,0]
        CoM_matrix[1,2] = - self.CoM[0,0]
        CoM_matrix[2,1] =   self.CoM[0,0]

        I = I - self.V_Gamma * np.dot(CoM_matrix,CoM_matrix)             # parallel axis theorem (mass = volume here)


        _, p_axis = np.linalg.eigh(I)
        

        return I, p_axis

    def set_domain_variables(self):       
        time_start = time.time() 
        ###         define boundary collocation points from collocation angles         ###
        
        # compute Gamma_col 3D points from (theta,phi) collocation points
        self.Gamma_col = self.gamma_xyz(self.Theta_col, self.Phi_col)
        self.r_col     = self.r(self.Theta_col, self.Phi_col)    
        self.param.N_col     = np.shape(self.Gamma_col)[1]        # number of collocation points on boundary

        # get normals and source points in Gamma_col points
        self.Normal_col, self.p_source, _ = self.compute_normals(self.Gamma_col, self.Theta_col, self.Phi_col)
        
        
        ###         define p_source less points, less points for QR decomposition         ###
        #theta_n_slices_less, arc_len_per_slice_less = self.slice_domain(self.param.n_slices_p_source)
        
        #self.Theta_p_source, self.Phi_p_source = self.compute_theta_phi_col(self.param.n_slices_p_source, theta_n_slices_less, arc_len_per_slice_less)
                
        # apply node repel algorithm to optimize collocation points if wanted
        #if self.param.do_node_repel:
        #    self.Theta_p_source, self.Phi_p_source = self.node_repel(theta_init, phi_init, self.param.node_repel_p, self.param.node_repel_n_max_iter) 
        #else:
        #    self.Theta_p_source, self.Phi_p_source = theta_init, phi_init
        
        # compute Gamma_col 3D points from (theta,phi) collocation points
        #self.Gamma_p_source = self.gamma_xyz(self.Theta_p_source, self.Phi_p_source)
        #self.r_p_source     = self.r(self.Theta_p_source, self.Phi_p_source)
        #self.N_p_source = np.shape(self.Gamma_p_source)[1]        # number of p_source points 
        
        # get source points in Gamma_col points
        #_, self.p_source = self.compute_normals(self.gamma_xyz(self.Theta_p_source, self.Phi_p_source), self.Theta_p_source, self.Phi_p_source)
        
        self.param.N_p_source     = np.shape(self.p_source)[1]        # number of source points for eigenfunction
        if self.param.operator == "DL-MPS" or self.param.operator == "MDL-MPS":
            self.param.N_p_source = (2*self.param.L+1)*(2*self.param.P+1)
        elif self.param.operator == "MDL-MPSrot":
            self.param.N_p_source = (2*self.param.P+1)
        
        # get normals for boundary integration
        Theta,Phi = np.meshgrid(self.param.theta_int,self.param.phi_int)      
        self.theta_int = np.reshape(Theta, (self.param.N_int, ) ) 
        self.phi_int = np.reshape(Phi, (self.param.N_int, ) )
        self.Gamma_int      = self.gamma_xyz(self.theta_int, self.phi_int)
        self.Normal_int, _, self.Normal_int_norm  = self.compute_normals(self.Gamma_int, self.theta_int, self.phi_int)
        
           
        # choose random interior points
        self.Gamma_interior = np.zeros((3,self.param.N_interior))
        i = 0
        while i < self.param.N_interior:
            rand_point = 1.5-3.0*np.random.rand(3,50)
            X_ = rand_point[0,:]; Y_ = rand_point[1,:]; Z_ = rand_point[2,:];
            
            R_, Theta_, Phi_ = self.r_theta_phi_from_xyz(X_,Y_,Z_)         # get angles from xyz coords

            admis_rand_point = rand_point[:,R_ < self.r(Theta_, Phi_)]  # check if point is admissible (interior point)
            
            for k in range(np.shape(admis_rand_point)[1]):
                if i < self.param.N_interior:
                    self.Gamma_interior[:,i] = admis_rand_point[:,k]
                    i = i + 1
        self.r_interior, self.Theta_interior, self.Phi_interior = self.r_theta_phi_from_xyz(self.Gamma_interior[0,:], self.Gamma_interior[1,:], self.Gamma_interior[2,:]) 
                                       
        ## print domain information
        time_end = time.time()
        print("Domain initialized with " + str(self.param.N_col) + " collocation points, " + str(self.param.N_p_source) + " source points, " + str(time_end-time_start) + " seconds")
    
    def set_theta_phi_col(self, theta_init=None, phi_init=None, do_node_repel=False, node_repel_n_max_iter=0):
        if theta_init is None:
            # make initial guess for collocation points on boundary

            # on-sphere distribution technique
            if self.param.operator == "DL-MPSrot" or self.param.operator == "MDL-MPSrot":
                theta_init = np.linspace(10**(-4), np.pi-10**(-4), self.param.N_col_target+1); phi_init = np.zeros(np.shape(theta_init))

                #theta_init, _ = leggauss(self.param.N_col_target); phi_init = np.zeros(np.shape(theta_init))

            else:
                theta_init, phi_init         = self.compute_theta_phi_init_sphere(self.param.N_col_target)

            #  phi-meridian slicing technique
            #theta_n_slices, arc_len_per_slice = self.slice_domain(self.param.n_slices)
            #theta_init, phi_init         = self.compute_theta_phi_init(self.param.n_slices, theta_n_slices, arc_len_per_slice)
               
        # apply node repel algorithm to optimize collocation points if wanted
        if do_node_repel:
            self.Theta_col, self.Phi_col = self.node_repel(theta_init, phi_init, self.param.node_repel_p, node_repel_n_max_iter) 
        else:
            self.Theta_col, self.Phi_col = theta_init, phi_init   
    
    def slice_domain(self, n_slices):
        # compute theta_i for slices
        theta_slices_ = np.zeros((n_slices+1,))
        i_slice = 1
        N_arc_len_int = 2**8
        bdy_arc_len_prev = np.zeros((N_arc_len_int,))
        dtheta = np.pi / N_arc_len_int
        
        # integrate arc length discrete
        theta_equi = np.linspace(dtheta,np.pi,num=N_arc_len_int)
        surface_points = self.gamma_xyz(theta_equi, np.zeros(np.shape(theta_equi)))
        for k in range(1,N_arc_len_int):
            bdy_arc_len_prev[k] = bdy_arc_len_prev[k-1] + np.linalg.norm(surface_points[:,k] - surface_points[:,k-1])
        
        # arc length of meridian at phi_0 = 0
        arc_len = bdy_arc_len_prev[-1]  #self.length_theta_curve(0.0)
        arc_len_per_slice_ = arc_len / (n_slices)                 # divide in n_slices pieces of equal arc length

        # find theta angles that make slices of equal length
        i_slice = 1
        for k in range(1,N_arc_len_int):
            if bdy_arc_len_prev[k] > i_slice * arc_len_per_slice_:
                theta_slices_[i_slice] = theta_equi[k]
                i_slice = i_slice + 1
                
        theta_slices_[-1] = np.pi
        
        return theta_slices_, arc_len_per_slice_

    #  phi-meridian slicing technique
    def compute_theta_phi_init(self,n_slices, theta_slices, arc_len_per_slice):
        # collocation points on domain boundary
        # first add points at theta_i = 0 and theta_i = pi (north pole)
        Theta_col = np.zeros((2,))
        Theta_col[0] = 10**(-4)
        Theta_col[1] = np.pi - 10**(-4)
        Phi_col = np.zeros((2,))
                
        # add (theta,phi)-points of inbetween theta_i slices
        for i in range(1, n_slices):
            n_phi_equi_i = int(np.ceil(self.length_phi_curve(theta_slices[i]) / arc_len_per_slice))
            
            dphi_equi_i = 2*np.pi / n_phi_equi_i
            phi_equi_i = np.linspace(0,2*np.pi-dphi_equi_i, num=n_phi_equi_i)
            Theta_col = np.hstack((   Theta_col, theta_slices[i]*np.ones((n_phi_equi_i,))  ))
            Phi_col   = np.hstack((   Phi_col, phi_equi_i ))
                       
        return Theta_col, Phi_col

    # on-sphere distribution technique
    def compute_theta_phi_init_sphere(self,n_col_target):
        # collocation points on domain boundary
        # first add points at theta_i = 0 and theta_i = pi (north pole)
        Theta_col = np.zeros((2,))
        Theta_col[0] = 10**(-4)
        Theta_col[1] = np.pi - 10**(-4)
        Phi_col = np.zeros((2,))

        n_slices = int( np.ceil(np.sqrt(n_col_target*np.pi/4)) )

        theta_slices = np.linspace(0, np.pi, n_slices)

        # add (theta,phi)-points of inbetween theta_i slices
        for i in range(1, n_slices-1):
            n_phi_equi_i = int( 2*np.ceil(np.sqrt(n_col_target*np.pi/4)*np.sin(theta_slices[i])) )
            
            phi_equi_i = np.linspace(0,2*np.pi, n_phi_equi_i+1)
            phi_equi_i = phi_equi_i[:-1]        # 0 == 2*pi, omit last angle
            Theta_col = np.hstack((   Theta_col, theta_slices[i]*np.ones((n_phi_equi_i,))  ))
            Phi_col   = np.hstack((   Phi_col, phi_equi_i ))
            
        #Theta_col = Theta_col + 0.01*rand(np.shape(Theta_col)) 
        #Phi_col   = Phi_col   + 0.01*rand(np.shape(Phi_col)[1])     
        
        return Theta_col, Phi_col
    
    
    # node repel optimization algorithm
    # fixes points at poles and let other points move
    def node_repel(self, theta_init, phi_init, p, n_max_iter):
    
        # fixe angles at poles
        theta_fixed = theta_init[0:2]
        phi_fixed   = phi_init[0:2]
        angles_init  = np.hstack( (theta_init[2:],  phi_init[2:] )  )
        n_angles = np.shape(theta_init)[0]-2

        def f(angles):
            
            theta_temp , phi_temp = np.hstack( (theta_fixed,angles[:n_angles]) ), np.hstack( (phi_fixed, angles[n_angles:])  )
            
            Gamma_temp = self.gamma_xyz(theta_temp, phi_temp)
            dtheta_Gamma_temp = self.dtheta_gamma_xyz(theta_temp, phi_temp)
            dphi_Gamma_temp   = self.dphi_gamma_xyz(theta_temp, phi_temp)
            diff_matrix_x = np.subtract.outer( Gamma_temp[0,:], Gamma_temp[0,:] );
            diff_matrix_y = np.subtract.outer( Gamma_temp[1,:], Gamma_temp[1,:] );
            diff_matrix_z = np.subtract.outer( Gamma_temp[2,:], Gamma_temp[2,:] );
            diff_xyz = np.sqrt(diff_matrix_x**2+diff_matrix_y**2+diff_matrix_z**2);
            
            E_matrix = 1/diff_xyz**p                 
            E_matrix[np.isnan(E_matrix)] = 0.0

            E = sum( [np.sum(E_matrix[i][:i]) for i in range(n_angles) ] )    #total energy

            return E
        
        def gradient_f(angles):
            
            theta_temp , phi_temp = np.hstack( (theta_fixed,angles[:n_angles]) ), np.hstack( (phi_fixed, angles[n_angles:])  )
            
            Gamma_temp = self.gamma_xyz(theta_temp, phi_temp)
            dtheta_Gamma_temp = self.dtheta_gamma_xyz(theta_temp, phi_temp)
            dphi_Gamma_temp   = self.dphi_gamma_xyz(theta_temp, phi_temp)
            diff_matrix_x = np.subtract.outer( Gamma_temp[0,:], Gamma_temp[0,:] );
            diff_matrix_y = np.subtract.outer( Gamma_temp[1,:], Gamma_temp[1,:] );
            diff_matrix_z = np.subtract.outer( Gamma_temp[2,:], Gamma_temp[2,:] );
            diff_xyz = np.sqrt(diff_matrix_x**2+diff_matrix_y**2+diff_matrix_z**2);
            
            E_matrix = 1/diff_xyz**(p+2)               
            E_matrix[np.isnan(E_matrix)] = 0.0
            
            dtheta_Gamma_temp_matrix_x = np.multiply.outer( dtheta_Gamma_temp[0,:], np.ones(np.shape(Gamma_temp[0,:])) )
            dtheta_Gamma_temp_matrix_y = np.multiply.outer( dtheta_Gamma_temp[1,:], np.ones(np.shape(Gamma_temp[1,:])) )
            dtheta_Gamma_temp_matrix_z = np.multiply.outer( dtheta_Gamma_temp[2,:], np.ones(np.shape(Gamma_temp[2,:])) )
            
            dphi_Gamma_temp_matrix_x = np.multiply.outer( dphi_Gamma_temp[0,:], np.ones(np.shape(Gamma_temp[0,:])) )
            dphi_Gamma_temp_matrix_y = np.multiply.outer( dphi_Gamma_temp[1,:], np.ones(np.shape(Gamma_temp[1,:])) )
            dphi_Gamma_temp_matrix_z = np.multiply.outer( dphi_Gamma_temp[2,:], np.ones(np.shape(Gamma_temp[2,:])) )
            
            # gradient in theta-direction
            dtheta_E = -p*E_matrix * (diff_matrix_x * dtheta_Gamma_temp_matrix_x + diff_matrix_y * dtheta_Gamma_temp_matrix_y + diff_matrix_z * dtheta_Gamma_temp_matrix_z )
            dtheta_E[np.isnan(dtheta_E)] = 0.0
            dtheta_E = np.sum(dtheta_E, axis=1)
            
            # gradient in phi-direction
            dphi_E = -p*E_matrix * (diff_matrix_x * dphi_Gamma_temp_matrix_x + diff_matrix_y * dphi_Gamma_temp_matrix_y + diff_matrix_z * dphi_Gamma_temp_matrix_z )
            dphi_E[np.isnan(dphi_E)] = 0.0
            dphi_E = np.sum(dphi_E, axis=1)
            
            gradient = np.hstack( (dtheta_E[2:], dphi_E[2:]) )

            return gradient
        

        angles_opt = scipy.optimize.fmin_bfgs(f, angles_init, fprime=gradient_f, gtol=1e-05, maxiter=n_max_iter)
        
        theta_opt = np.array(angles_opt[:n_angles])
        phi_opt = np.array(angles_opt[n_angles:])
        
        theta_opt , phi_opt = np.hstack( (theta_fixed,theta_opt ) ) , np.hstack( (phi_fixed, phi_opt)  )
        
        return theta_opt, phi_opt
    

    def compute_normals(self,gamma, theta, phi):
        # normal vectors in collocation points
        dphi_gamma_temp = self.dphi_gamma_xyz(theta,phi)         # tangetial at collocation point along phi direction
        dtheta_gamma_temp = self.dtheta_gamma_xyz(theta,phi)     # tangetial at collocation point along theta direction
        Normal_temp = np.cross(dphi_gamma_temp.T,dtheta_gamma_temp.T).T  # cross product for normal
        Normal_norm = np.sqrt( np.sum(Normal_temp**2, axis = 0) );   
        Normal_temp[0,:] = Normal_temp[0,:]/Normal_norm          #normalize normals
        Normal_temp[1,:] = Normal_temp[1,:]/Normal_norm
        Normal_temp[2,:] = Normal_temp[2,:]/Normal_norm
        Normal_col = 1.0*Normal_temp                             #copy normals for Normal_col
                               
        # temporarily compute shifted points through small normal displacement in current normal direction
        p_source_temp_plus  = gamma + 0.01 * Normal_col  
        
        # compute sphere coord angles of those points
        R_plus, Theta_plus, Phi_plus   = self.r_theta_phi_from_xyz(p_source_temp_plus[0,:],p_source_temp_plus[1,:],p_source_temp_plus[2,:])
        ind_flip = R_plus<self.r(Theta_plus, Phi_plus)                      # indices where normals must be flipped around
        Normal_col[:,ind_flip] = - Normal_col[:,ind_flip]                   # flip normals accordingly, now all normals point outward

        # define p_source
        p_source = gamma + self.param.p_beta * Normal_col  

        return Normal_col, p_source, Normal_norm

    # Define radius function
    # defines the variable radius and its derivatives for given Fourier
    # coefficients

    def r(self, theta, phi):
        r = np.dot(Y_lm(self.param.l, self.param.m, theta, phi),self.c[0,:])
        return r 

    # first derivatives
    def dr_dtheta(self, theta, phi):   
        dr_dtheta_ = np.dot(dtheta_Y_lm(self.param.l, self.param.m, theta, phi),self.c[0,:])
        return dr_dtheta_

    def dr_dphi(self, theta, phi):      
        dr_dphi_ = np.dot(dphi_Y_lm(self.param.l, self.param.m, theta, phi),self.c[0,:])
        return dr_dphi_

    # second derivatives
    def dr_dtheta2(self, theta, phi):   
        dr_dtheta_ = np.dot(dtheta2_Y_lm(self.param.l, self.param.m, theta, phi),self.c[0,:])
        return dr_dtheta_

    def dr_dphidtheta(self, theta, phi):      
        dr_dphi_ = np.dot(dphidtheta_Y_lm(self.param.l, self.param.m, theta, phi),self.c[0,:])
        return dr_dphi_

    def dr_dphi2(self, theta, phi):      
        dr_dphi_ = np.dot(dphi2_Y_lm(self.param.l, self.param.m, theta, phi),self.c[0,:])
        return dr_dphi_

    # computes integral f(theta,phi) sin(theta) dtheta dphi 
    def integrate_over_surface(self, f):
        # f must be able to evaluate arrays
        # build (theta, phi) grid
        Theta, Phi = np.meshgrid(self.param.theta_int, self.param.phi_int)      
        theta_long = np.reshape(Theta, (self.param.N_int, ) ) 
        phi_long = np.reshape(Phi, (self.param.N_int, ) )
        
        #print(Theta)
        #print(theta_long)
        #print(np.reshape( theta_long, (self.param.N_phi_int, self.param.N_theta_int)))
        #print(Phi)
        #print(np.shape(np.reshape( phi_long, (self.param.N_phi_int, self.param.N_theta_int))))
                
        # integrate over phi, then over theta
        integral = np.dot( self.param.theta_weights_int ,  self.param.dphi_int * np.sum(np.reshape( f(theta_long, phi_long), (self.param.N_phi_int, self.param.N_theta_int) ), axis = 0 )  )
        
        return integral

    # compute length of curve on surface, theta in [0, pi], phi_0 = 0 fixed
    ## !!! BROKEN !!! DO NOT USE
    def length_theta_curve(self, phi_0):
        # np.pi/2 * scales quadrature to [0, pi] ???
        arc_len = np.pi/2 * np.dot(self.param.theta_weights_int, np.sqrt( self.r(   self.param.theta_int,phi_0*np.ones(np.shape(self.param.theta_int))   )**2 +  self.dr_dtheta(   self.param.theta_int,phi_0*np.ones(np.shape(self.param.theta_int))   )**2  ))
        return arc_len
    
    # compute length of curve on surface, theta_0 fixed   , phi in [0, 2*pi]
    def length_phi_curve(self, theta_0):
        # weight of np.sin(theta_0) scales x,y coordinate   --> gives correct arc_len in theta_0-plane
        arc_len = self.param.dphi_int * np.sum( np.sqrt( np.sin(theta_0)**2 * self.r(   theta_0*np.ones(np.shape(self.param.phi_int)), self.param.phi_int   )**2 +  self.dr_dphi(   theta_0*np.ones(np.shape(self.param.phi_int)), self.param.phi_int   )**2  ))
        return arc_len

    def gamma_xyz(self, theta, phi):
        r_ = self.r(theta, phi)
        x = r_*np.sin(theta)*np.cos(phi)
        y = r_*np.sin(theta)*np.sin(phi)
        z = r_*np.cos(theta)

        gamma_xyz_ = np.vstack((x,y,z))

        return gamma_xyz_

    def dtheta_gamma_xyz(self, theta, phi):
        dtheta_r_ = self.dr_dtheta(theta, phi)
        r_ = self.r(theta, phi)
        x = dtheta_r_*np.sin(theta)*np.cos(phi) + r_*np.cos(theta)*np.cos(phi)
        y = dtheta_r_*np.sin(theta)*np.sin(phi) + r_*np.cos(theta)*np.sin(phi)
        z = dtheta_r_*np.cos(theta)             - r_*np.sin(theta)

        dtheta_gamma_xyz_ = np.vstack((x,y,z))

        return dtheta_gamma_xyz_

    def dphi_gamma_xyz(self, theta, phi):
        dphi_r_ = self.dr_dphi(theta, phi)
        r_ = self.r(theta, phi)
        x = dphi_r_*np.sin(theta)*np.cos(phi) - r_*np.sin(theta)*np.sin(phi)
        y = dphi_r_*np.sin(theta)*np.sin(phi) + r_*np.sin(theta)*np.cos(phi)
        z = dphi_r_*np.cos(theta)  

        dphi_gamma_xyz_ = np.vstack((x,y,z))

        return dphi_gamma_xyz_

    def dtheta2_gamma_xyz(self, theta, phi):
        dtheta_r_ = self.dr_dtheta(theta, phi)
        dtheta2_r_ = self.dr_dtheta2(theta, phi)
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        r_ = self.r(theta, phi)
        x = (dtheta2_r_*sin_theta + 2*dtheta_r_*cos_theta - r_*sin_theta )*np.cos(phi)
        y = (dtheta2_r_*sin_theta + 2*dtheta_r_*cos_theta - r_*sin_theta )*np.sin(phi)
        z = (dtheta2_r_*cos_theta - 2*dtheta_r_*sin_theta - r_*cos_theta )

        dtheta2_gamma_xyz_ = np.vstack((x,y,z))

        return dtheta2_gamma_xyz_

    def dphidtheta_gamma_xyz(self, theta, phi):
        dtheta_r_ = self.dr_dtheta(theta, phi)
        dphi_r_ = self.dr_dphi(theta, phi)
        dphidtheta_r_ = self.dr_dphidtheta(theta, phi)
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)
        r_ = self.r(theta, phi)
        x = (dphidtheta_r_*cos_phi - dtheta_r_*sin_phi)*sin_theta + (dphi_r_*cos_phi - r_*sin_phi)*cos_theta 
        y = (dphidtheta_r_*sin_phi + dtheta_r_*cos_phi)*sin_theta + (dphi_r_*sin_phi + r_*cos_phi)*cos_theta 
        z = np.zeros(np.shape(x))

        dtheta2_gamma_xyz_ = np.vstack((x,y,z))

        return dtheta2_gamma_xyz_

    def dphi2_gamma_xyz(self, theta, phi):
        dphi_r_ = self.dr_dphi(theta, phi)
        dphi2_r_ = self.dr_dphi2(theta, phi)
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)
        r_ = self.r(theta, phi)
        x = (dphi2_r_*cos_phi - 2*dphi_r_*sin_phi - r_*cos_phi )*np.sin(theta)
        y = (dphi2_r_*sin_phi + 2*dphi_r_*cos_phi - r_*sin_phi )*np.sin(theta)
        z = np.zeros(np.shape(x))

        dphi2_gamma_xyz_ = np.vstack((x,y,z))

        return dphi2_gamma_xyz_

    def r_theta_phi_from_xyz(self, X_, Y_, Z_):
        R_ = np.sqrt(X_**2+Y_**2+Z_**2)
        Theta_ = np.arccos(Z_/R_)
        Phi_ = np.arctan(Y_/X_)
        Phi_[np.logical_and(X_<0,Y_>=0)] = Phi_[np.logical_and(X_<0,Y_>=0)] + np.pi
        Phi_[np.logical_and(X_<0,Y_<0)] = Phi_[np.logical_and(X_<0,Y_<0)]-np.pi
        Phi_[np.logical_and(X_==0,Y_>0)] = np.pi/2
        Phi_[np.logical_and(X_==0,Y_<0)] = -np.pi/2
        Phi_[np.logical_and(X_==0,Y_==0)] = 0.0
        return R_, Theta_, Phi_

    def get_c(self):
        return self.c
    
    def get_theta_phi_col(self):
        return self.Theta_col, self.Phi_col


#################################################################



###      END OF PARAM AND DOMAIN DEFINTIONS                  ###



#################################################################
























#################################################################



###      OPTIMIZATION ROUTINES                                ###



#################################################################






def random_population(param, N_pop):    

    C_pop = np.zeros((N_pop,param.len_c))

    sigma = 0.2                                     # base variance of coefficients
    dw = 1.0                                        
    weight_vector = 2.0*np.exp(-dw*(param.l[1:])**0.8)     # modifies variance of coefficients
    C_temp = normal(loc=0.0,scale=sigma,size=(N_pop,param.len_c-1)) * np.outer(np.ones((N_pop,)), weight_vector)     # normal distributed coefficients
    C_temp[:,1:4] = 0.05*C_temp[:,1:4]
    C_pop[:,0] = 2*np.sqrt(np.pi)
    C_pop[:,1:] = C_temp

    # single out special directions with 50% chance
    for l in range(N_pop):#
        for k in range(2,5):
            if rand()>0.7:
                p = randint(k**2,(k+1)**2-1)       # index of special direction
                C_pop[l,k**2:((k+1)**2)] = rand()*C_pop[l,k**2:((k+1)**2)]
                C_pop[l,p] = 3*(1.0-2*rand())/k**2

    return C_pop


# Genetic optimization routine
# optimizes domains with selection and reproduction rules
def genetic_optimization(param):

    #param.p_beta = 0.05                             # adjust p_beta to avoid singularities where there are none for esp. weird domains

    # initialization of domain population (much random)
    
    sum_pop = np.zeros((param.N_pop,))
    E_crit_pop = np.zeros((param.N_pop,param.n))

    
    C_pop = random_population(param,param.N_pop)
    
    C_pop_new = C_pop
    sum_pop_new = sum_pop
    
    #plot_all_domains_from_population(C_pop, param)

    # evaluate fitness for 1:N_best domains
    for m in range(param.N_best):
        time_start_indiv = time.time()
        domain = Domain(C_pop[m,:][np.newaxis],param)
        domain.rescale_domain()               # rescale and redistribute collocation points 
        domain.set_theta_phi_col(theta_init=None, phi_init=None, do_node_repel=param.do_node_repel, node_repel_n_max_iter=domain.param.node_repel_n_max_iter)
        domain.set_domain_variables()         # set collocation and source points
        sum_n, E_crit_temp, _, _ = direct_problem(domain,param,0)
        sum_pop[m] = sum_n
        E_crit_pop[m,:] = E_crit_temp[:param.n]
        
        time_end_indiv = time.time()
        print(str(m)+", "+str(sum_n)+", Elapsed time: " + str(time_end_indiv-time_start_indiv) + " seconds")
    

    # genetic algorithm loop
    for j in range(param.N_iter-1):
        
        time_start = time.time()
        
        print("--- Iteration " + str(j) + " ---")
        
        # evaluate fitness for N_best+1:N_pop domains
        for m in range(param.N_best,param.N_pop):
            time_start_indiv = time.time()
            domain = Domain(C_pop[m,:][np.newaxis],param)
            domain.rescale_domain()               # rescale and redistribute collocation points 
            domain.set_theta_phi_col(theta_init=None, phi_init=None, do_node_repel=param.do_node_repel, node_repel_n_max_iter=domain.param.node_repel_n_max_iter)
            domain.set_domain_variables()         # set collocation and source points
            sum_n, E_crit_temp, _, _ = direct_problem(domain,param,0)
            sum_pop[m] = sum_n
            E_crit_pop[m,:] = E_crit_temp[:param.n]
            
            time_end_indiv = time.time()
            print(str(m)+", "+str(sum_n)+", Elapsed time: " + str(time_end_indiv-time_start_indiv) + " seconds")
            
        # Sort domains wrt sum_n value
        sorted_indices = np.argsort(sum_pop)
        C_pop = C_pop[sorted_indices,:]
        sum_pop = sum_pop[sorted_indices]
        E_crit_pop = E_crit_pop[sorted_indices,:]
        
        # Write population to file
        filename_out = param.file_out_name_ga + "_" + str(j) 
        for i in range(param.N_pop):
            write_to_file(filename_out,C_pop[i,:],sum_pop[i],E_crit_pop[i,:])
        
        # Selection
        C_pop_new[:param.N_best,:] = C_pop[:param.N_best,:]
        sum_pop_new[:param.N_best] = sum_pop[:param.N_best]
        print("Top 5 objective function values:")  
        print(sum_pop_new[0:5])

        # Reproduction
        for k in range(param.N_best,param.N_pop-param.N_rand):
            p_1 = randint(param.N_best)       # index parent 1
            p_2 = (  p_1 + 1 + randint(param.N_best-1)  ) % param.N_best   # index parent 2 (must be not equal p_1)
            t = rand()                  # interpolation parameter
            C_pop_new[k,1:] = t*C_pop[p_1,1:]+(1-t)*C_pop[p_2,1:]

        # Add random domains
        B_temp = normal(loc=0.0,scale=sigma,size=(param.N_rand,param.len_c-1)) * np.outer(np.ones((param.N_rand,)), weight_vector)     # normal distributed coefficients variance smaller for higher frequencies
        C_pop_new[-param.N_rand:,1:] = A_temp
        
        # regularize coefficients to avoid singularities
        for i in range(param.N_best,param.N_pop):
            c_temp = regularize_coeff(C_pop_new[i,:][np.newaxis],param)
            C_pop_new[i,:] = a_temp

        # Take new population
        C_pop = C_pop_new
        sum_pop = sum_pop_new
        
        param.p_beta = 0.1 * ( 1.0 - 0.8**(j+1) )       # for next iteration increase p_source point distances
        
        time_end = time.time()
        
        print("Elapsed time: " + str(time_end-time_start) + " seconds")


    # evaluate fitness for N_best+1:N_pop domains a last time
    for m in range(param.N_best,param.N_pop):
        time_start_indiv = time.time()
        domain = Domain(C_pop[m,:][np.newaxis],param)
        domain.rescale_domain()               # rescale and redistribute collocation points 
        domain.set_theta_phi_col(theta_init=None, phi_init=None, do_node_repel=param.do_node_repel, node_repel_n_max_iter=domain.param.node_repel_n_max_iter)
        domain.set_domain_variables()         # set collocation and source points
        sum_n, E_crit_temp, _, _ = direct_problem(domain,param,0)
        sum_pop[m] = sum_n
        E_crit_pop[m,:] = E_crit_temp[:param.n]
            
        time_end_indiv = time.time()
        print(str(m)+", "+str(sum_n)+", Elapsed time: " + str(time_end_indiv-time_start_indiv) + " seconds")

    # final sorted population
    sorted_indices = np.argsort(sum_pop)
    C_pop = C_pop[sorted_indices,:]
    sum_pop = sum_pop[sorted_indices]    
    
    filename_out = param.file_out_name_ga + "_final"
    for i in range(N_pop):
        write_to_file(filename_out,C_pop[i,:],sum_pop[i],E_crit_pop[i,:])
    
    
# regularize (shrink) coefficients if the boundary comes to close to origin 
# and spikes appear
def regularize_coeff(c_in,param):
    max_dev = 1
    while max_dev>0.5*param.p_beta:
        domain = Domain(c_in,param)
        domain.rescale_domain()               # rescale and redistribute collocation points 
        domain.set_theta_phi_col(theta_init=None, phi_init=None, do_node_repel=param.do_node_repel, node_repel_n_max_iter=domain.param.node_repel_n_max_iter)
        domain.set_domain_variables()         # set collocation and source points

        radius_f = domain.r(param.t_col)

        d_away = 6.0

        max_dev = np.max(d_away*param.p_beta - radius_f)
        if max_dev > 0:
            scale_fac = (c_in[0,0]-d_away*param.p_beta)/(c_in[0,0]-d_away*param.p_beta+max_dev)
            c_in[0,1:] = scale_fac*a_in[0,1:]
            
        c = c_in   
        
    return c


# Optimize coefficients by applying random deviations
#
def random_optimization(c,sum_n, param):

    domain = Domain(c,param)
    domain.rescale_domain()               # rescale and redistribute collocation points 
    domain.set_theta_phi_col(theta_init=None, phi_init=None, do_node_repel=param.do_node_repel, node_repel_n_max_iter=domain.param.node_repel_n_max_iter)
    Theta_col_cur, Phi_col_cur = domain.get_theta_phi_col()

    while param.n_steps < param.max_steps:
        
        time_start = time.time()
        
        # randomize coefficients
        c_temp = (1+param.dev_max-2*param.dev_max*rand(1,param.len_c))*c
        
        domain = Domain(c_temp,param)
        domain.rescale_domain()               # rescale and redistribute collocation points 
        domain.set_theta_phi_col(theta_init=Theta_col_cur, phi_init=Phi_col_cur, do_node_repel=param.do_node_repel, node_repel_n_max_iter=5)
        domain.set_domain_variables()         # set collocation and source points
        sum_n_temp, E_crit_temp, _, _ = direct_problem(domain,param,0)
        
        # if sum is better, keep coefficients
        if sum_n_temp < sum_n:
            sum_n = sum_n_temp
            E_crit = E_crit_temp
            c = domain.get_c()
            print("Better domain found with value: " + str(sum_n))
            write_to_file(param.file_out_name_r,c[0,:],sum_n,E_crit)
        
        param.n_steps = param.n_steps+1
        
        time_end = time.time()
        
        print("Elapsed time: " + str(time_end-time_start) + " seconds")
        

# Gradient descent optimization routine
# Optimizes sums of eigenvalues by gradient descent method
def gradient_descent_optimization(c_in,domainClass,param):

    total_time_start = time.time()

    # set functions dependent on operator
    if param.operator == "DL" or param.operator == "DL-MPS" or param.operator == "DL-MPSrot":
        print("*****************************************************")
        print("* Shape Optimization for Dirichlet Laplacian in R^3 *")
        print("*****************************************************")
    elif param.operator == "MDL" or param.operator == "MDL-MPS" or param.operator == "MDL-MPSrot":
        print("**************************************************************")
        print("* Shape Optimization for Magnetic Dirichlet Laplacian in R^3 *")
        print("**************************************************************")
        
    # Domain initialization
    c = c_in
    shape_c = np.shape(c)
    
    # Initialize stepwise save variables
    c_iter = np.zeros((param.max_steps,shape_c[0],shape_c[1]))
    d_iter = np.zeros((param.max_steps,shape_c[0],shape_c[1]))
    sum_n_iter = np.zeros((param.max_steps,1))
    E_crit_iter = np.zeros((param.max_steps,param.n))
    mult_n_iter = np.zeros((param.max_steps,1))
    Theta_col_cur, Phi_col_cur = np.array([0.0]), np.array([0.0])

    # Gradient descent loop
    n_steps = 0; beta_opt = 10**(-5); beta_mult = 1.0; beta_max = 1.0 	# some starting values
    phase = 'gradadd'
    while n_steps < param.max_steps:

        print("--- Iteration "+str(n_steps)+" ---")

        # plot current domain
        # tbd here

        # solve direct problem
        print("Compute eigenvalues of current domain")
        time_start = time.time()
        
        domain = domainClass(c, param)
        domain.rescale_domain()               # rescale domain initially
        c = domain.get_c()
        domain.set_theta_phi_col(theta_init=None, phi_init=None, do_node_repel=param.do_node_repel, node_repel_n_max_iter=40)     # do a bit more initially
        domain.set_domain_variables()         # set collocation and source points
        Theta_col_cur, Phi_col_cur = domain.get_theta_phi_col()

        print("max r: " + str(np.max(domain.r_col)) )
        print("min r: " + str(np.min(domain.r_col)) )


        sum_n, E_crit, mult_n, V, dE_dB = direct_problem(domain,param,1)
        
        sum_n_iter[n_steps,0] = sum_n
        E_crit_iter[n_steps,:] = E_crit[0:param.n]
        mult_n_iter[n_steps,0] = mult_n
        
        print("Objective function values: ")
        print(sum_n_iter[0:n_steps+1,0])

        write_to_file(param.file_out_name,c[0,:],sum_n,E_crit)

        # check if eigenvalue gap for n-th eigenvalue is small
        gapconverged = True
        if mult_n > 1:
            gapconverged = (abs(E_crit_iter[n_steps,-1]-E_crit_iter[n_steps,-mult_n]) < 100*param.eps)
        print("Current eigenvalue gap is: " + str(abs(E_crit_iter[n_steps,-1]-E_crit_iter[n_steps,-mult_n])) + ", gapconverged: " + str(gapconverged))
        
        # check on convergence
        convergence_condition = (n_steps > 2) and gapconverged and (abs(sum_n_iter[n_steps-1] - sum_n_iter[n_steps]) < param.eps)
        print("Converged: " + str(convergence_condition) )
        if convergence_condition: 
            print("Objective function has converged within eps-tolerance!")
            break

        time_end = time.time()
        print("Elapsed time: " + str(time_end-time_start) + " seconds")

                # do gradient descent
        print("Compute gradient and apply line search")
        time_start = time.time()
        n_V = max(mult_n,param.sum_length,param.n_V_current)            # param.sum_length = max(param.sum_length, mult_n); n_V = param.sum_length; 
        print("Multiplicity: " + str(mult_n) + " - Sum length: " + str(param.sum_length) + " - p0: " + str(param.p0)) 
        d_all = np.zeros((n_V,shape_c[0],shape_c[1]))  # individual eigenvalue gradients
        d = np.zeros((shape_c[0],shape_c[1]))        # gradient for objective

        # compute all individual gradients
        for m in range(n_V):
            d_all[m,...] = eigval_gradient(domain,E_crit[param.n-1-m],V[:,m], dE_dB[m])

        d_all_temp = np.zeros((n_V,shape_c[0]*shape_c[1]))
        for k in range(n_V):
            d_all_temp[k,:] = d_all[k,...].reshape((shape_c[0]*shape_c[1],))       # make gradients (matrix-form) to long vectors

        # compute mean norm      
        d_norms = np.zeros((n_V,))
        for m in range(n_V):    
            d_norms[m] = np.linalg.norm(d_all_temp[m,:])
        max_norm = np.max(d_norms)

        # assemble full gradient or optimize in case of eigenvalues that got very close
        beta_reduce = 1.0                           # reduces beta_opt in case multiplicity is detected, but grad_opt is not viable anymore
        if n_V == param.sum_length:
            print("no multiplicity detected - adding gradients")
            phase = 'gradadd'
            beta_reduce = 0.9
        elif (abs(sum_n_iter[n_steps-1] - sum_n_iter[n_steps]) < 20*param.eps):
            print("last decrease was < 20*param.eps - adding gradients")
            phase = 'gradadd'
            beta_reduce = 0.5
        else:
            print("multiplicity detected - optimizing gradient")
            phase = 'gradopt'
        
        # depending on the current phase, build the search direction
        if phase == 'gradadd':                       
            for m in range(param.sum_length):    
                d = d + (E_crit[param.n-1-m]/sum_n)**(param.p0-1) * param.sum_weight[max(-1-m,-param.sum_length)] * d_all[m,...]
            beta_mult = param.beta_mult_phase_gradadd
        elif phase == 'gradopt': 
            if param.sum_length == 1:
                param.n_V_current = n_V                                                      # always optimize 
            d, f_opt = optimize_d_direction_combination(d_all_temp.T)
            d = d.reshape((shape_c[0],shape_c[1]))                                          # transform long vector back to matrix-form
            d = np.abs(f_opt)*d 
            print("gradients norm comparison:")
            print(d_norms)
            print(np.abs(f_opt))  
            beta_mult = param.beta_mult_phase_gradopt

        print(d)
                
        # optimize on line
        beta_max = beta_mult/np.linalg.norm(d)  #max_norm #  
        print("beta_max = " + str(beta_max)) 
        beta_interval = np.array([0, beta_max])    # beta interval in which line search is performed
        beta_opt = gr_min_line_search(c, domainClass, d,param, n_V, beta_interval, Theta_col_cur, Phi_col_cur); 
        print("beta_opt = " + str(beta_opt)) 
        
        c = c - beta_opt*d[0,:]
        
        # rescale new coefficients
        domain = Domain(c,param)
        domain.rescale_domain()               # rescale and redistribute collocation points 
        c = domain.get_c()
        domain.set_theta_phi_col(theta_init=Theta_col_cur, phi_init=Phi_col_cur, do_node_repel=param.do_node_repel, node_repel_n_max_iter=domain.param.node_repel_n_max_iter)
        domain.set_domain_variables()         # set collocation and source points
        Theta_col_cur, Phi_col_cur = domain.get_theta_phi_col()     # update current angles
        
        # save new coefficients and gradient
        c_iter[n_steps,...] = c
        d_iter[n_steps,...] = d
        
        param.n_steps = n_steps
        n_steps = n_steps+1
        
        time_end = time.time()
        print("Elapsed time: " + str(time_end-time_start) + " seconds")
        
    total_time_end = time.time()
    print("Total elapsed time: " + str(total_time_end-total_time_start) + " seconds")


# Gradient descent line search
# search for minimum of objective function along negative gradient d
def gr_min_line_search(c, domainClass, d,param, mult_number, beta_interval, Theta_col_cur, Phi_col_cur):
    
    param_temp = param
    param_temp.set_sum_length(mult_number)

    gr = (np.sqrt(5) + 1) / 2
    # beta stores interval and midpoints on which golden ratio search works
    beta = np.array([beta_interval[0], beta_interval[1], beta_interval[1] - (beta_interval[1] - beta_interval[0]) / gr, beta_interval[0] + (beta_interval[1] - beta_interval[0]) / gr])
    sum_beta = np.array([0.0, 0.0, 0.0, 0.0]);    # stores intermediate objective function values 
    sum_beta_needed = [0,0,1,1]    # tells which midpoints in GR search have to be newly calculated

    # golden ratio search
    phase = 'presearch'
    while abs(beta[1] - beta[0]) > param_temp.beta_rel*beta[0] or beta[0] == 0.0 :
        # calculate new value for new betas       
        if sum_beta_needed[2] == 1:
            c2 = c - beta[2]*d[0,:]
            domain2 = domainClass(c2,param)
            domain2.rescale_domain()               # rescale and redistribute collocation points 
            domain2.set_theta_phi_col(theta_init=Theta_col_cur, phi_init=Phi_col_cur, do_node_repel=False, node_repel_n_max_iter=0)
            domain2.set_domain_variables()         # set collocation and source points
            sum_n2, _, _, _, _ = direct_problem(domain2,param_temp,0)
            sum_beta[2] = sum_n2

        if sum_beta_needed[3] == 1:
            c3 = c - beta[3]*d[0,:]
            domain3 = domainClass(c3,param)
            domain3.rescale_domain()               # rescale and redistribute collocation points 
            domain3.set_theta_phi_col(theta_init=Theta_col_cur, phi_init=Phi_col_cur, do_node_repel=False, node_repel_n_max_iter=0)
            domain3.set_domain_variables()         # set collocation and source points
            sum_n3, _, _, _, _ = direct_problem(domain3,param_temp,0)
            sum_beta[3] = sum_n3

        if phase == 'presearch':                # increase search interval size, if right boundary is lower than left
            if sum_beta[2] > sum_beta[3] and beta[1]<param.beta_max:
                beta = 2.0*beta
                sum_beta_needed = [0,0,1,1];  
            else:
                phase = 'search'
                
        if phase == 'search':
            # reassign beta interval and midpoints
            if sum_beta[2] < sum_beta[3]:
                beta[1] = beta[3]
                beta[3] = beta[2]
                sum_beta[3] = sum_beta[2]
                beta[2] = beta[1] - (beta[1] - beta[0]) / gr
                sum_beta_needed = [0,0,1,0];  
            else:
                beta[0] = beta[2]
                beta[2] = beta[3]
                sum_beta[2] = sum_beta[3]
                beta[3] = beta[0] + (beta[1] - beta[0]) / gr;
                sum_beta_needed = [0,0,0,1];  
        
        print(beta)
        print(sum_beta[2:])

    beta_opt = (beta[1] + beta[0]) / 2

    return beta_opt

    
# Find eigenfrequencies for given domain 
# last argument can be used to give only n-th eigenfreq without koeff for eigenfunction
def direct_problem(domain,param,V_needed):
    
    time_start = time.time()

    n_sing = domain.param.N_col
    
    # set functions dependent on operator
    if param.operator == "DL":        
        A = lambda E: A_DirichletLaplacian(domain, E)
        eigf_norm = eigf_norm_DirichletLaplacian
        eigf_bnd = eigf_bnd_DirichletLaplacian
    
    elif param.operator == "DL-MPS" or param.operator == "DL-MPSrot":    
        #n_sing = (2*L+1)*(2*P+1)
        A = lambda E: A_MPScyl(domain, E)
        eigf_norm = eigf_norm_MPS
        eigf_bnd = eigf_bnd_MPS
    
    ### elif param.operator == "MDL":
        
    elif param.operator == "MDL-MPS" or param.operator == "MDL-MPSrot":    
        A = lambda E: A_MPScyl(domain, E)
        eigf_norm = eigf_norm_MPS
        eigf_bnd = eigf_bnd_MPS
    
    
    
    def sing1A(E, k_sing):      # only scalar E
        B = A(E)
        sing_E = np.zeros((k_sing,))
        Q, _ = np.linalg.qr(B)             
        _, s, _ = scipy.sparse.linalg.svds(Q[:n_sing,:], k=k_sing, which='SM')
        sing_E = s

        return sing_E

    
    # find eigenfrequencies by searching sing1A for minima
    interval = [param.interval_start, param.interval_end];  # search interval for eig.frq
    Nk = param.Nk;                           # no. of 
    tol = 10**(-10);                      # eig.frq accuracy tolerance
    filter_tol = 2*tol;                      # eig.frq accuracy tolerance

    # first eigenvalue search
    E_crit = search_eigval_interval(sing1A, interval, param.Nk, tol)


    # search iteratively on finer mesh if necessary
    dlambda = (interval[1]-interval[0])/param.Nk; 
    Nk = 30                                         # sing1A resolution for finer mesh
    n_Iter_fine =  0                                # counts refining iterations
    while len(E_crit)<param.n or n_Iter_fine < param.n_Iter_fine_min:   
        
        E_crit_temp=np.array([])        # where new mins are temporarily saved
        
        # search around already found minima 
        for m in range(min(len(E_crit),param.n)):
            
            if sing1A(E_crit[m], 2)[1] > 0.1:           # skip finer search around simple eigenvalues (where second singular value is large)
                continue
            
            interval = [max(E_crit[m]-5*dlambda, param.interval_start), min(E_crit[m]+5*dlambda,param.interval_end)]

            E_crit_temp = np.append(E_crit_temp,search_eigval_interval(sing1A, interval, Nk, tol))

            # filter out already found E_crit and ones possibly found below a proven absolute boundary
            #dist_to_E_crit = np.min(np.abs(np.subtract.outer(E_crit_temp,E_crit)),1)            # minimal distance to another E_crit in already known E_crit
            #E_crit_temp=E_crit_temp[np.logical_and(np.greater(dist_to_E_crit,filter_tol) , np.greater(E_crit_temp, 4.2))];
            
            # add newly found E_crit_temp to E_crit   
            E_crit = np.append(E_crit, E_crit_temp)
            
            # filter out all E_crit that are the same within filter_tol and those which have sing1A too bad 
            E_crit2 = [0.0]
            for k in range(len(E_crit)):
                if np.min(np.abs(np.subtract.outer(E_crit[k],E_crit2))) >= filter_tol: 
                    E_crit2 = np.append(E_crit2, E_crit[k])
            E_crit = np.sort(E_crit2[1:])

            # quit if enough new E_crit were found
            if len(E_crit)>=param.n:
                break
        
        print("dlambda = " + str(dlambda)); 
        dlambda = 0.35*dlambda             # new sing1A resolution in lambda space
        n_Iter_fine = n_Iter_fine + 1
        
        # leave loop, if refining does not find more eigenvalues and print an error
        if dlambda < filter_tol:
            print("ERROR: could not find enough E_crit, dlambda < filter_tol !!!")
            print("dlambda = " + str(dlambda) + " < " + str(filter_tol) + " = filter_tol")
            break

    time_end = time.time()
    if param.verbose == 1:
        print("Elapsed time: " + str(time_end-time_start) + " seconds")
        print("E_crit = " + str(E_crit))
    
    # if not enough eigenfrequencies found, fill up E_crit with param.interval_end
    if len(E_crit)<param.n:
        E_crit = np.append(E_crit, (param.n-len(E_crit))*[param.interval_end])
        print("Using upper interval boundary for remaining eigenfrequencies")
 
    

    # save multiplicity of n-th eigenvalue and all eig.frequencies in mult
    mult_n = 1
    k = param.n-1
    while k > 0 and np.abs(E_crit[k]-E_crit[k-1]) < param.mult_tol:
        mult_n = mult_n + 1
        k = k - 1
    
    # compute coefficients for L2-normalized eigenfunctions
    bnd = [0.45, 0.45, 1.65]
    dh = 0.03
    n_V = max(mult_n,param.sum_length,param.n_V_current)            #param.sum_length = max(param.sum_length, mult_n); n_V = param.sum_length;
    V = np.zeros((domain.param.N_p_source,n_V), dtype=complex)
    dE_dB = np.zeros((n_V,))

    if V_needed == 1:
        for m in range(n_V):
            s = np.nan
            E_temp = E_crit[param.n-1-m]

            # try to catch NaN singular values by wiggling the EV a little
            while np.isnan(s) or s == 0.0:
                B = A(E_temp)
                Q, R = np.linalg.qr(B)
                _, s, w_temp = scipy.sparse.linalg.svds(Q[:n_sing,:], k=1, which='SM')
                print("minimal singular value: " + str(s) + ", E:" + str(E_temp))
                E_crit[param.n-1-m] = E_temp
                E_temp = E_temp + 10**(-7)*rand()
            
            V_temp = np.linalg.solve(R, w_temp.conj().T)
            
            # evalutate eigenfunction on boundary to verify
            #w = eigf_bnd(domain.Theta_col,domain.Phi_col,E_temp,V_temp,domain)
    
            
            L2norm, dE_dB_temp = eigf_norm(E_crit[param.n-1-m],V_temp,domain,dh,bnd)
            print("L2 norm before: " + str(L2norm) )
            
            V[:,m] = V_temp.T / L2norm
            dE_dB[m] = dE_dB_temp
    
    sum_n = np.sum( (param.sum_weight[(param.n-param.sum_length):param.n]*E_crit[(param.n-param.sum_length):param.n]**param.p0) )**(1.0/param.p0) 
    print(sing1A(E_crit[0], 1))
    return sum_n, E_crit, mult_n, V, dE_dB


# Search for eigenvalues in interval
# searches for minima of f = log(|det(A(Energies))|) in interval
def search_eigval_interval(sing1A, interval, Nk, tol):

    dlambda_cur = (interval[1] - interval[0]) / Nk

    if interval[0] >= 200.0:              # at high energy, finer evaluation at lower boundary
        Energies_start = interval[0] - 1 + np.exp(np.linspace(0, np.log(1+6*dlambda_cur), 50))      # finer eval at 
        Energies_end   = np.linspace(interval[0]+7*dlambda_cur, interval[1], Nk+1)
        Energies = np.append(Energies_start, Energies_end)
    else: 
        Energies = np.linspace(interval[0], interval[1], Nk+1)
    
    a=np.zeros((1,len(Energies)))
    
    # evaluate function on interval in Nk equidistant points
    #a = f(Energies)
    for j in range(len(Energies)):
        a[:,j] = sing1A(Energies[j],1)

    a[np.isnan(a)] = 10**(-8)       # overwrite, if we get nan at center
        
    if debug > 0:
        #plot f = log(|det(A)|) over Energies
        plt.plot(Energies,a[0,:])
        #plt.plot(Energies,a[1,:])
        plt.show()
    
    # find local min of function
    E_local_max = Energies[argrelmax(a[0,:])]
    E_local_min = Energies[argrelmax(-a[0,:])]

    if len(E_local_max) > 0:
        if E_local_max[0] > E_local_min[0]:
            E_local_max = np.append(interval[0], E_local_max)
        if E_local_max[-1] < E_local_min[-1]:
            E_local_max = np.append(E_local_max, interval[1])
    else:
        E_local_max = interval
    
    
    mins = np.array([]);

    # search only if there is more than one local min between interval boundaries found
    if len(E_local_min) >= 1:
        # search for local minima between subsequent local maxima and also last
        # maximum and right interval boundary
        
        for j in range(len(E_local_min)):
            local_search_interval        = [max(E_local_max[j],E_local_min[j]-dlambda_cur), min(E_local_max[j+1],E_local_min[j]+dlambda_cur)]

            #print(local_search_interval)
            local_min = gr_min_search(lambda E: sing1A(E,1), local_search_interval, tol)
            s_loc = sing1A(local_min,1)
            if s_loc < 10**(-3):
                mins = np.append(mins,local_min);
            else:
                print("bad E_crit found! singA 10**(-3) tolerance: " + str(local_min) + ", s_loc = " + str(s_loc) )
            #local_search_interval_values = [sing1A(local_search_interval[0],1)[0], sing1A(local_search_interval[1],1)[0]]
            #mins = np.append(mins,Wsearch_eigval_interval(lambda E: sing1A(E,1), local_search_interval, local_search_interval_values, tol))
            #res = scipy.optimize.minimize(f, 0.5*(local_search_interval[0]+local_search_interval[1]), method = 'BFGS')
            
            #res  = scipy.optimize.minimize_scalar(lambda E: sing1A(E,1), (local_search_interval[0], local_search_interval[1]))
            #mins = np.append(mins,res.x)
                
        #print(mins)

        # delete errenous mins at interval boundaries
        mins = mins[ np.logical_and(np.greater(np.subtract(mins,interval[0]),2*tol) , np.greater(np.subtract(interval[1],mins),2*tol)) ]  

    return mins




#######################################
###   Routines for eigenfunctions   ###
#######################################

# Gradient of eigenvalues wrt Fourier coefficients
# computes the gradient of eigenvalue lambda = E_crit wrt Fourier coefficients
def eigval_gradient(domain, E_crit, V,  dE_dB):  
   
    if domain.param.operator == "DL":
        dn_eigf = dn_eigf_DirichletLaplacian
    elif domain.param.operator == "DL-MPS" or domain.param.operator == "DL-MPSrot" or domain.param.operator == "MDL-MPS" or domain.param.operator == "MDL-MPSrot":
        dn_eigf = dn_eigf_MPS
        
    d = np.zeros((1,domain.param.len_c))
    eigval = E_crit
    
    dn_eigf_temp = dn_eigf(domain.theta_int,domain.phi_int,E_crit, V,domain); 
    
    # evaluation formula for derivatives with quadrature
    # constant part of integrand
    hadamard_integrand = ( (2.0/3.0) * (eigval - domain.param.B0*dE_dB) - np.abs(dn_eigf_temp)**2 ) * (np.sum(domain.Gamma_int*domain.Normal_int,0)/domain.r(domain.theta_int,domain.phi_int)) * (domain.Normal_int_norm /np.sin(domain.theta_int))  # for surface element: domain.Normal_int_norm /np.sin(domain.theta_int)  ### account for integral transformation to be able to apply gauss-legendre in theta 
    #hadamard_integrand_eig = ( - np.abs(dn_eigf_temp)**2 ) * (np.sum(domain.Gamma_int*domain.Normal_int,0)/domain.r(domain.theta_int,domain.phi_int)) * (domain.Normal_int_norm /np.sin(domain.theta_int))  # for surface element: domain.Normal_int_norm /np.sin(domain.theta_int)  ### account for integral transformation to be able to apply gauss-legendre in theta #

    # integrate hadamard_integrand with j-th spherical harmonic over surface
    for j in range(domain.param.len_c):
        integrand_ = lambda theta, phi: hadamard_integrand[np.newaxis].T * Y_lm(np.array([domain.param.l[j]]),np.array([domain.param.m[j]]),theta,phi)
        d[0,j] = domain.integrate_over_surface(integrand_)##

        #integrand_eig = lambda theta, phi: hadamard_integrand_eig[np.newaxis].T * Y_lm(np.array([domain.param.l[j]]),np.array([domain.param.m[j]]),theta,phi)
        #d_eig[0,j] = domain.integrate_over_surface(integrand_eig)              
        
    #print("d_eig = ")
    #print(d_eig[0,:15])
    return d



###   Routines for eigenfunctions   ###


# evaluate a MFS eigenfunction
# for Dirichlet Laplacian on meshgrid X, Y, Z
def eigf_DirichletLaplacian(X,Y,Z,E,alpha,domain):
    diff_matrix_x = np.subtract.outer( X, domain.p_source[0,:])
    diff_matrix_y = np.subtract.outer( Y, domain.p_source[1,:])   
    diff_matrix_z = np.subtract.outer( Z, domain.p_source[2,:])    
    diff_xyz = np.sqrt(diff_matrix_x**2+diff_matrix_y**2+diff_matrix_z**2)

    # find out which points are inside the domain
    R, Theta, Phi = domain.r_theta_phi_from_xyz(X, Y, Z)    
    R = np.reshape( R, (np.prod(np.shape(X)),) )
    Theta = np.reshape( Theta, (np.prod(np.shape(X)),) )
    Phi = np.reshape( Phi, (np.prod(np.shape(X)),) )
    
    ind_comp = np.greater(R, domain.r(Theta,Phi))                  # point indices where computation is necessary (points inside domain)
    ind_comp = np.reshape( ind_comp, np.shape(X) )
    
    out = np.zeros(np.shape(ind_comp))
    out[ind_comp] = 1.0

    X_dim = np.shape(X)
    W = np.zeros((X_dim[0],X_dim[1],X_dim[2],domain.param.N_p_source), dtype = 'complex')
    W = np.exp(1j*np.sqrt(E)*diff_xyz)/(4*np.pi*diff_xyz)

    W[ind_comp,:] = 0.0         # set eigenfunction zero outside domain
    W = np.dot(W, alpha) #[:,:,:,0]  

    ## plot integration points for L2-norm calculation
    #fig = plt.figure()
    #ax = plt.axes(projection='3d')
    #ax.set_aspect('equal')
    #ax.set_xlim((-1,1))
    #ax.set_ylim((-1,1))
    #ax.set_zlim((-1,1))
    #ax.scatter3D(X[ind_comp],Y[ind_comp],Z[ind_comp])
    #plt.grid(True)
    #plt.xlabel("x")
    #plt.ylabel("y")
    #plt.show()
    if debug > 1:
        ## plot abs(u)**2 over z slices
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        for i in range(np.shape(X)[-1]):
            fig.clear(True) 
            ax = plt.axes(projection='3d')
            #ax.set_aspect('equal')
            ax.set_title("abs(u(x,y,z))**2 for z = " +str(Z[0,0,i]))
            ax.plot_surface(X[:,:,i],Y[:,:,i], np.abs(W[:,:,i,0])**2, cmap='plasma', edgecolor='none')
            #ax.scatter3D(eigf_bnd(theta_,phi_,E,alpha,domain))
            plt.pause(0.05)
        plt.show()

    return W, ind_comp


# evaluate a MFS eigenfunction on boundary
# for Dirichlet Laplacian arrays of angles (theta,phi)
# ! Only for testing purposes ! to compute L^infty norm on boundary
def eigf_bnd_DirichletLaplacian(theta_,phi_,E,alpha,domain):
    surface_xyz = domain.gamma_xyz(theta_,phi_)
    X = surface_xyz[0,:]
    Y = surface_xyz[1,:]
    Z = surface_xyz[2,:]
    
    #fig = plt.figure()
    #ax = plt.axes(projection='3d')
    #ax.set_aspect('equal')
    #ax.scatter3D(X,Y,Z)

    diff_matrix_x = np.subtract.outer( X, domain.p_source[0,:])
    diff_matrix_y = np.subtract.outer( Y, domain.p_source[1,:])   
    diff_matrix_z = np.subtract.outer( Z, domain.p_source[2,:])    
    diff_xyz = np.sqrt(diff_matrix_x**2+diff_matrix_y**2+diff_matrix_z**2)
    
    W = np.dot(np.exp(1j*np.sqrt(E)*diff_xyz)/(4*np.pi*diff_xyz), alpha)  
    plt.plot(np.abs(W))
    plt.show()
    #W[np.isnan(W)] = 0.0                  # set eigenfunction zero outside domain, which is zero everywhere where W=NaN

    return W





# L^2-norm of a MFS eigenfunction
# summing over a discrete grid
def eigf_norm_DirichletLaplacian(E,alpha,domain,dh,bnd):
    x=np.arange(-bnd[0], bnd[0], dh) #np.arange(-bnd, bnd, dh)
    y=np.arange(-bnd[1], bnd[1], dh) #np.arange(-bnd, bnd, dh)
    z=np.arange(-bnd[2], bnd[2], dh) #np.arange(-bnd, bnd, dh)
    X,Y,Z = np.meshgrid(x,y,z)
    
    W, _ = eigf_DirichletLaplacian(X,Y,Z,E,alpha,domain)
    
    

    L2norm = dh*np.sqrt(dh) * np.sqrt(  np.sum( np.abs(W)**2) )       #  integrate |u|^2 numerically

    return L2norm, 0.0

























# evaluate a MPS eigenfunction
# for Dirichlet Laplacian on meshgrid X, Y, Z

def eigf_MPS(X,Y,Z,E,alpha,domain):
    
    L=domain.param.L
    P=domain.param.P
    dp = domain.param.dp_E(E)
    
    # find out which points are inside the domain
    R, Theta, Phi = domain.r_theta_phi_from_xyz(X, Y, Z)    
    R = np.reshape( R, (np.prod(np.shape(X)),) )
    Theta = np.reshape( Theta, (np.prod(np.shape(X)),) )
    Phi = np.reshape( Phi, (np.prod(np.shape(X)),) )
    Z_flat = np.reshape( Z, (np.prod(np.shape(X)),) )
    R_xy = np.sqrt(R**2 - Z_flat**2)
    
    ind_comp = np.greater(R, domain.r(Theta,Phi))                  # point indices where computation is necessary (points inside domain)
    ind_comp = np.reshape( ind_comp, np.shape(X) )
    
    A_matrix = np.zeros((len(R),domain.param.N_p_source), dtype='complex')
    i=0
    if domain.param.operator == "DL-MPS" or domain.param.operator == "MDL-MPS":
        for l_ in range(-L,L+1):
            for p_ in range(-P,P+1):
                A_matrix[:, i] = domain.param.psi(R_xy, Phi, Z_flat, l_, dp*p_, E)
                i=i+1
    if domain.param.operator == "DL-MPSrot" or domain.param.operator == "MDL-MPSrot":
        for p_ in range(-P,P+1):
            A_matrix[:, i] = domain.param.psi(R_xy, Phi, Z_flat, 0, dp*p_, E)
            i=i+1
    
    W = np.dot(A_matrix,alpha)
    X_dim = np.shape(X)
    W = np.reshape(W,(X_dim[0],X_dim[1],X_dim[2]))
    W[ind_comp] = 0.0         # set eigenfunction zero outside domain
        
    if debug > 1:
        ## plot abs(u)**2 over z slices
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        for i in range(np.shape(X)[-1]):
            fig.clear(True) 
            ax = plt.axes(projection='3d')
            #ax.set_aspect('equal')
            ax.set_title("abs(u(x,y,z))**2 for z = " +str(Z[0,0,i]))
            ax.plot_surface(X[:,:,i],Y[:,:,i], np.abs(W[:,:,i])**2, cmap='plasma', edgecolor='none')
            #ax.scatter3D(eigf_bnd(theta_,phi_,E,alpha,domain))
            plt.pause(0.05)
        plt.show()

    return W, ind_comp

def eigf_bnd_MPS(theta_,phi_,E_,alpha,domain):
    L=domain.param.L
    P=domain.param.P
    dp = domain.param.dp_E(E_)
    
    r_ = domain.r(theta_,phi_)
    surface_xyz = domain.gamma_xyz(theta_,phi_)
    z_ = surface_xyz[2,:]
    r_xy = np.sqrt(r_**2 - z_**2)
    
    A_matrix = np.zeros((len(r_),domain.param.N_p_source), dtype='complex')
    i=0
    if domain.param.operator == "DL-MPS" or domain.param.operator == "MDL-MPS":
        for l_ in range(-L,L+1):
            for p_ in range(-P,P+1):
                A_matrix[:, i] = domain.param.psi(r_xy, phi_, z_, l_, dp*p_, E_)
                i=i+1
    if domain.param.operator == "DL-MPSrot" or domain.param.operator == "MDL-MPSrot":
        for p_ in range(-P,P+1):
            A_matrix[:, i] = domain.param.psi(r_xy, phi_, z_, 0, dp*p_, E_)
            i=i+1
    
    W = np.dot(A_matrix,alpha)
    plt.plot(np.abs(W))
    plt.show()
    return W

# L^2-norm of a MPS eigenfunction
# summing over a discrete grid
def eigf_norm_MPS(E,alpha,domain,dh,bnd):
    x=np.arange(-bnd[0], bnd[0], dh)
    y=np.arange(-bnd[1], bnd[1], dh)
    z=np.arange(-bnd[2], bnd[2], dh)
    X,Y,Z = np.meshgrid(x,y,z)
    W, _ = eigf_MPS(X,Y,Z,E,alpha,domain)       # == u
    absW2 = np.abs(W)**2                        # == |u|^2
    L2norm = dh**1.5 * np.sqrt(  np.sum( absW2 ) )      #  integrate |u|^2 numerically
    #print(L2norm)
    
    dE_dB = 0.0
    if debug > 3 and (domain.param.operator == "DL-MPS" or domain.param.operator == "DL-MPSrot"):
        G = grad_eigf2_MPS(X,Y,Z,E,alpha,domain) 
        G = G / L2norm**2                          # normalize |\nabla u|^2 
        G[np.isnan(G)] = 0.0
        print("Dirichlet energy numerical: " + str(dh**3 * np.sum(G)  ) )
    if domain.param.operator == "MDL-MPS" or domain.param.operator == "MDL-MPSrot":
        G = grad_eigf2_MPS(X,Y,Z,E,alpha,domain)   # == | \nabla u|^2 over grid
        absW2 = absW2 / L2norm**2                  # normalize |u|^2 
        G = G / L2norm**2                          # and |\nabla u|^2 
        G[np.isnan(G)] = 0.0
        dE_dB = (E + 0.25*domain.param.B0**2 * dh**3 * np.sum((X**2+Y**2) * absW2 ) - dh**3 * np.sum(G) ) /domain.param.B0  
    
    return L2norm, dE_dB
































# normal derivative of a MFS eigenfunction on boundary
# vectorized
def dn_eigf_DirichletLaplacian(theta,phi,E,alpha,domain):

    surface_xyz = domain.gamma_xyz(theta, phi)          # get x,y,z coords of points on boundary

    
    ### for TESTING ONLY: finite difference normal derivative ###
    #dh = 0.0001
    #
    #X = surface_xyz[0,:]-dh*domain.Normal_int[0,:]
    #Y = surface_xyz[1,:]-dh*domain.Normal_int[1,:]
    #Z = surface_xyz[2,:]-dh*domain.Normal_int[2,:]
    #diff_matrix_x = np.subtract.outer( X, domain.p_source[0,:])
    #diff_matrix_y = np.subtract.outer( Y, domain.p_source[1,:])   
    #diff_matrix_z = np.subtract.outer( Z, domain.p_source[2,:])    
    #diff_xyz = np.sqrt(diff_matrix_x**2+diff_matrix_y**2+diff_matrix_z**2)
    #W = np.dot(np.exp(1j*np.sqrt(E)*diff_xyz)/(4*np.pi*diff_xyz), alpha)  
    #
    #X2 = surface_xyz[0,:] #+dh*domain.Normal_int[0,:]
    #Y2 = surface_xyz[1,:] #+dh*domain.Normal_int[0,:]
    #Z2 = surface_xyz[2,:] #+dh*domain.Normal_int[0,:]
    #diff_matrix_x2 = np.subtract.outer( X2, domain.p_source[0,:])
    #diff_matrix_y2 = np.subtract.outer( Y2, domain.p_source[1,:])   
    #diff_matrix_z2 = np.subtract.outer( Z2, domain.p_source[2,:])    
    #diff_xyz2 = np.sqrt(diff_matrix_x2**2+diff_matrix_y2**2+diff_matrix_z2**2)
    #W2 = np.dot(np.exp(1j*np.sqrt(E)*diff_xyz2)/(4*np.pi*diff_xyz2), alpha)
    #
    #dn_eigf_dh = (W2-W)/dh
    #X=np.zeros((1,1,1)); Xplus=np.zeros((1,1,1));
    #Y=np.zeros((1,1,1)); Yplus=np.zeros((1,1,1));
    #Z=np.zeros((1,1,1)); Zplus=np.zeros((1,1,1));
    #X[0,0,0] = 0.0; Xplus[0,0,0] = 0.1;
    #Y[0,0,0] = 0.0; Yplus[0,0,0] = 0.2;
    #Z[0,0,0] = 0.0; Zplus[0,0,0] = 0.05;
    #W, _ = eigf_DirichletLaplacian(X,Y,Z,E,alpha,domain)
    #Wplus, _ = eigf_DirichletLaplacian(Xplus,Yplus,Zplus,E,alpha,domain)
    #print("abs " + str( np.abs(W[0,0,0]) ) )
    #print("abs plus" + str( np.abs(Wplus[0,0,0]) ) )
    ##############################################################

    # compute gradient
    gradient_u = np.zeros((3,np.shape(surface_xyz)[1]), dtype=complex)
    diff_matrix_x = np.subtract.outer( surface_xyz[0,:], domain.p_source[0,:])
    diff_matrix_y = np.subtract.outer( surface_xyz[1,:], domain.p_source[1,:])
    diff_matrix_z = np.subtract.outer( surface_xyz[2,:], domain.p_source[2,:])
    dist_temp = np.sqrt(diff_matrix_x**2+diff_matrix_y**2++diff_matrix_z**2)
    
    deriv     = np.exp(1j*np.sqrt(E)*dist_temp)/(4*np.pi*dist_temp**2) * (1j* np.sqrt(E) - 1.0 / dist_temp )
    
    gradient_u[0,:] = np.dot( diff_matrix_x * deriv, alpha) 
    gradient_u[1,:] = np.dot( diff_matrix_y * deriv, alpha) 
    gradient_u[2,:] = np.dot( diff_matrix_z * deriv, alpha) 
        
    # scalar product of gradients with normals
    dn_eigf_ = np.sum(gradient_u * domain.Normal_int, 0)

    #dn_eigf_ = np.sqrt(np.sum(np.abs(gradient_u)**2, 0))

    #print("max diff in dn_eigf = " + str(np.max(np.abs(dn_eigf_-dn_eigf_dh)/np.abs(dn_eigf_))) )



    return dn_eigf_


# normal derivative of a MPS eigenfunction on boundary
# vectorized
def dn_eigf_MPS(theta,phi,E,alpha,domain):
    L=domain.param.L
    P=domain.param.P
    dp = domain.param.dp_E(E)
    
    r_ = domain.r(theta,phi)
    surface_xyz = domain.gamma_xyz(theta,phi)
    z_ = surface_xyz[2,:]
    r_xy = np.sqrt(r_**2 - z_**2)
    
    # compute gradient
    gradient_u = np.zeros((3,len(r_)), dtype='complex')
    
    dpsi_dr_matrix = np.zeros((len(r_),domain.param.N_p_source), dtype='complex')
    dpsi_dphi_matrix = np.zeros((len(r_),domain.param.N_p_source), dtype='complex')
    dpsi_dz_matrix = np.zeros((len(r_),domain.param.N_p_source), dtype='complex')
    i=0
    
    if domain.param.operator == "DL-MPS" or domain.param.operator == "MDL-MPS":
        for l_ in range(-L,L+1):
            for p_ in range(-P,P+1):
                dpsi_dr_matrix[:, i] = domain.param.dpsi_dr(r_xy, phi, z_, l_, dp*p_, E)
                dpsi_dphi_matrix[:, i] = domain.param.dpsi_dphi(r_xy, phi, z_, l_, dp*p_, E)
                dpsi_dz_matrix[:, i] = domain.param.dpsi_dz(r_xy, phi, z_, l_, dp*p_, E)
                i=i+1
    if domain.param.operator == "DL-MPSrot" or domain.param.operator == "MDL-MPSrot":       
        for p_ in range(-P,P+1):
            dpsi_dr_matrix[:, i] = domain.param.dpsi_dr(r_xy, phi, z_, 0, dp*p_, E)
            dpsi_dphi_matrix[:, i] = domain.param.dpsi_dphi(r_xy, phi, z_, 0, dp*p_, E)
            dpsi_dz_matrix[:, i] = domain.param.dpsi_dz(r_xy, phi, z_, 0, dp*p_, E)
            i=i+1
    
    deriv_matrix_x = np.multiply.outer(np.cos(phi), np.ones((len(alpha),))) * dpsi_dr_matrix - np.multiply.outer(np.sin(phi)/r_xy, np.ones((len(alpha),))) * dpsi_dphi_matrix
    deriv_matrix_y = np.multiply.outer(np.sin(phi), np.ones((len(alpha),))) * dpsi_dr_matrix + np.multiply.outer(np.cos(phi)/r_xy, np.ones((len(alpha),))) * dpsi_dphi_matrix
    deriv_matrix_z = dpsi_dz_matrix
    
    gradient_u[0,:] = np.dot( deriv_matrix_x , alpha) 
    gradient_u[1,:] = np.dot( deriv_matrix_y , alpha) 
    gradient_u[2,:] = np.dot( deriv_matrix_z , alpha) 
    
    ### for TESTING ONLY: finite difference normal derivative ###
    if debug > 3:
        print("----------- dn_eigf_surface test -----------")
        print("gradientt      shapes ")
        print(np.shape(np.dot( deriv_matrix_x , alpha)) )
        print(np.shape(gradient_u))
        
        dh = 0.0001
        X=np.zeros((1,1,1)); Xplus=np.zeros((1,1,1));
        Y=np.zeros((1,1,1)); Yplus=np.zeros((1,1,1));
        Z=np.zeros((1,1,1)); Zplus=np.zeros((1,1,1));
        X[0,0,0] = surface_xyz[0,330]; Xplus[0,0,0] = surface_xyz[0,330] - dh;
        Y[0,0,0] = surface_xyz[1,330]; Yplus[0,0,0] = surface_xyz[1,330] - dh;
        Z[0,0,0] = surface_xyz[2,330]; Zplus[0,0,0] = surface_xyz[2,330] + dh;
        
        W, _ = eigf_MPS(X,Y,Z,E,alpha,domain)
        Wx, _ = eigf_MPS(Xplus,Y,Z,E,alpha,domain)
        Wy, _ = eigf_MPS(X,Yplus,Z,E,alpha,domain)
        Wz, _ = eigf_MPS(X,Y,Zplus,E,alpha,domain)
        grad_fd_x = -(Wx[0,0,0]-W[0,0,0])/dh
        grad_fd_y = -(Wy[0,0,0]-W[0,0,0])/dh
        grad_fd_z = (Wz[0,0,0]-W[0,0,0])/dh
        print("x,y,z,u:")
        print(X,Y,Z)
        print(Xplus,Yplus,Zplus)
        print(W,Wx,Wy,Wz)
        print("---------------- grad xyz --------------")
        print("FD:")
        print([grad_fd_x, grad_fd_y, grad_fd_z])
        print("exact:")
        print(gradient_u[:, 330])
            
        X[0,0,0] = 0.0; Xplus[0,0,0] = 0.1;
        Y[0,0,0] = 0.0; Yplus[0,0,0] = 0.2;
        Z[0,0,0] = 0.0; Zplus[0,0,0] = 0.05;
        
        W, _ = eigf_MPS(X,Y,Z,E,alpha,domain)
        Wplus, _ = eigf_MPS(Xplus,Yplus,Zplus,E,alpha,domain)
        
        print("abs " + str( np.abs(W[0,0,0]) ) )
        print("abs plus" + str( np.abs(Wplus[0,0,0]) ) )
            
    #############################################################
        
    # scalar product of gradients with normals
    dn_eigf_ = np.sum(gradient_u * domain.Normal_int, 0)

    #dn_eigf_ = np.sqrt(np.sum(np.abs(gradient_u)**2, 0))

    #print("max diff in dn_eigf = " + str(np.max(np.abs(dn_eigf_-dn_eigf_dh)/np.abs(dn_eigf_))) )

    return dn_eigf_




# compute |\nabla u|^2 in domain
# meshgridded
def grad_eigf2_MPS(X,Y,Z,E,alpha,domain):
    L=domain.param.L
    P=domain.param.P
    dp = domain.param.dp_E(E)
    
    # find out which points are inside the domain and reshape meshgrid to long array
    R, Theta, Phi = domain.r_theta_phi_from_xyz(X, Y, Z)    
    r_ = np.reshape( R, (np.prod(np.shape(X)),) )
    theta = np.reshape( Theta, (np.prod(np.shape(X)),) )
    phi = np.reshape( Phi, (np.prod(np.shape(X)),) )
    z_ = np.reshape( Z, (np.prod(np.shape(X)),) )
    r_xy = np.sqrt(r_**2 - z_**2)
    
    ind_comp = np.greater(r_, domain.r(theta,phi))                  # point indices where computation is necessary (points inside domain)
    
    # compute gradient
    gradient_u = np.zeros((3,len(z_)), dtype='complex')
    
    dpsi_dr_matrix   = np.zeros((len(r_),domain.param.N_p_source), dtype='complex')
    dpsi_dphi_matrix = np.zeros((len(r_),domain.param.N_p_source), dtype='complex')
    dpsi_dz_matrix   = np.zeros((len(r_),domain.param.N_p_source), dtype='complex')
    i=0     
    if domain.param.operator == "DL-MPS" or domain.param.operator == "MDL-MPS":
        for l_ in range(-L,L+1):
            for p_ in range(-P,P+1):
                dpsi_dr_matrix[:, i]   = domain.param.dpsi_dr(r_xy, phi, z_, l_, dp*p_, E)
                dpsi_dphi_matrix[:, i] = domain.param.dpsi_dphi(r_xy, phi, z_, l_, dp*p_, E)
                dpsi_dz_matrix[:, i]   = domain.param.dpsi_dz(r_xy, phi, z_, l_, dp*p_, E)
                i=i+1
    if domain.param.operator == "DL-MPSrot" or domain.param.operator == "MDL-MPSrot":
        for p_ in range(-P,P+1):
            dpsi_dr_matrix[:, i]   = domain.param.dpsi_dr(r_xy, phi, z_, 0, dp*p_, E)
            dpsi_dphi_matrix[:, i] = domain.param.dpsi_dphi(r_xy, phi, z_, 0, dp*p_, E)
            dpsi_dz_matrix[:, i]   = domain.param.dpsi_dz(r_xy, phi, z_, 0, dp*p_, E)
            i=i+1
    
    deriv_matrix_x = np.multiply.outer(np.cos(phi), np.ones((len(alpha),))) * dpsi_dr_matrix - np.multiply.outer(np.sin(phi)/r_xy, np.ones((len(alpha),))) * dpsi_dphi_matrix
    deriv_matrix_y = np.multiply.outer(np.sin(phi), np.ones((len(alpha),))) * dpsi_dr_matrix + np.multiply.outer(np.cos(phi)/r_xy, np.ones((len(alpha),))) * dpsi_dphi_matrix
    deriv_matrix_z = dpsi_dz_matrix
    
    gradient_u[0,:] = np.dot( deriv_matrix_x , alpha)[:,0]
    gradient_u[1,:] = np.dot( deriv_matrix_y , alpha)[:,0]
    gradient_u[2,:] = np.dot( deriv_matrix_z , alpha)[:,0]
    
    gradient_u2 = np.sum(np.abs(gradient_u)**2, 0)
    
    
    ### for TESTING ONLY: finite difference normal derivative ###
    if debug > 3:
        print("----------- grad_eigf2_MPS test -----------")
        print("gradientt      shapes ")
        print(np.shape(np.dot( deriv_matrix_x , alpha)) )
        print(np.shape(gradient_u))
        dh = 0.0001
        k = len(z_)//2 +135
        x_ = np.reshape( X, (np.prod(np.shape(X)),) )
        y_ = np.reshape( Y, (np.prod(np.shape(Y)),) )
        Xtemp=np.zeros((1,1,1)); Xplus=np.zeros((1,1,1));
        Ytemp=np.zeros((1,1,1)); Yplus=np.zeros((1,1,1));
        Ztemp=np.zeros((1,1,1)); Zplus=np.zeros((1,1,1));
        #Xtemp[0,0,0] = x_[k]; Xplus[0,0,0] = x_[k] + dh;
        #Ytemp[0,0,0] = y_[k]; Yplus[0,0,0] = y_[k] + dh;
        #Ztemp[0,0,0] = z_[k]; Zplus[0,0,0] = z_[k] + dh;
        Xtemp[0,0,0] = 0.59930012; Xplus[0,0,0] = 0.59930012 - dh;
        Ytemp[0,0,0] = 0.02944172; Yplus[0,0,0] = 0.02944172 - dh;
        Ztemp[0,0,0] = 0.15750324; Zplus[0,0,0] = 0.15750324 - dh;
        W, _ = eigf_MPS(Xtemp,Ytemp,Ztemp,E,alpha,domain)
        Wx, _ = eigf_MPS(Xplus,Ytemp,Ztemp,E,alpha,domain)
        Wy, _ = eigf_MPS(Xtemp,Yplus,Ztemp,E,alpha,domain)
        Wz, _ = eigf_MPS(Xtemp,Ytemp,Zplus,E,alpha,domain)
        grad_fd_x = -(Wx[0,0,0]-W[0,0,0])/dh
        grad_fd_y = -(Wy[0,0,0]-W[0,0,0])/dh
        grad_fd_z = -(Wz[0,0,0]-W[0,0,0])/dh
        print("x,y,z,u:")
        print(Xtemp,Ytemp,Ztemp)
        print(Xplus,Yplus,Zplus)
        print(W,Wx,Wy,Wz)
        print("---------------- grad xyz --------------")
        print("FD:")
        print([grad_fd_x, grad_fd_y, grad_fd_z])
        print("exact:")
        print(gradient_u[:, k])
            
        print("---------------- grad xyz abs2 --------------")
        print("FD:")
        print(np.abs(grad_fd_x)**2 +np.abs(grad_fd_y)**2+np.abs( grad_fd_z)**2)
        print("exact:")
        print(gradient_u2[k])
            
    #############################################################   
    
    
    gradient_u2[ind_comp] = 0.0                          # set eigenfunction zero outside domain
    gradient_u2 = np.reshape(gradient_u2,np.shape(X))    # reshape long array back to meshgrid
           
       
       
    return gradient_u2
































#########################################################
### Matrix building routines with different bases
#########################################################


# Laplace Greens Fct. for MFS
def A_DirichletLaplacian(domain, E):

    gamma = np.hstack( (domain.Gamma_col, domain.Gamma_interior) )
    diff_matrix_x = np.subtract.outer( gamma[0,:], domain.p_source[0,:] );
    diff_matrix_y = np.subtract.outer( gamma[1,:], domain.p_source[1,:] );
    diff_matrix_z = np.subtract.outer( gamma[2,:], domain.p_source[2,:] );
    diff_xyz2 = diff_matrix_x**2+diff_matrix_y**2+diff_matrix_z**2;
    diff_xyz = np.sqrt(diff_xyz2)
    
    A_matrix = 1.0/(4*np.pi)*np.exp(1j*np.multiply.outer(np.sqrt(E), diff_xyz))/np.multiply.outer(1,diff_xyz);

    return A_matrix


# Magnetic Laplace Greens Fct. for MFS (series representation)
def A_MagneticDirichletLaplacian(domain, E, eps_add=10**(-4), n_max=10):
    # assumes x,y have dimesion (3,M)
    gamma = np.hstack( (domain.Gamma_col, domain.Gamma_interior) )
    x = gamma
    y = domain.p_source
    B = domain.param.B0
    
    rhoxy2 = np.subtract.outer(x[0,:],y[0,:])**2 + np.subtract.outer(x[1,:],y[1,:])**2
    absz = np.abs(np.subtract.outer(x[0,:],y[0,:]))
    
    add=0.0+1j*0.0
    psum_full = 0.0+1j*0.0
    psum = 1.0
    n=0
        
    while np.max(np.abs(psum))> eps_add and n_max <400: # /max(np.abs(psum_full), 1.0) :
        print(np.max(np.abs(psum)))
        psum = 0.0+1j*0.0
        while n<n_max: 
            kn = np.emath.sqrt( (2*n+1)*B - E )
            add = np.exp(-kn * absz - 0.25*B*rhoxy2 ) / kn * scipy.special.laguerre(n)(0.5*B*rhoxy2)
            psum = psum + add
            n=n+1
            
        psum_full = psum_full + psum
        n_max = int(np.ceil(1.25*n_max))
        print(psum_full[:3,:3])
        print(n_max)
    psum_full = 0.25*B/np.pi *  np.exp( -1j*0.5*B*(np.multiply.outer(x[0,:],y[1,:])-np.multiply.outer(x[1,:],y[0,:])) )  * psum_full

    return psum_full


# cylinder coord basis fct. for MPS
def A_MPScyl(domain, E_):
    L=domain.param.L
    P=domain.param.P
    dp = domain.param.dp_E(E_)
    
    phi_ = np.hstack( (domain.Phi_col, domain.Phi_interior) )
    z_ = np.hstack( (domain.Gamma_col[2,:], domain.Gamma_interior[2,:]) )
    r_ = np.hstack( (domain.r_col, domain.r_interior) )
    r_xy = np.sqrt(r_**2 - z_**2)    
    
    A_matrix = np.zeros((len(r_xy),domain.param.N_p_source), dtype='complex')
    i=0
    if domain.param.operator == "DL-MPS" or domain.param.operator == "MDL-MPS":
        for l_ in range(-L,L+1):
            for p_ in range(-P,P+1):
                A_matrix[:, i] = domain.param.psi(r_xy, phi_, z_, l_, dp*p_, E_)
                i=i+1
    if domain.param.operator == "DL-MPSrot" or domain.param.operator == "MDL-MPSrot":
        for p_ in range(-P,P+1):
            A_matrix[:, i] = domain.param.psi(r_xy, phi_, z_, 0, dp*p_, E_)
            i=i+1

    return A_matrix





















#########################################################
### psi basis and derivatives for Dirichlet Laplacian ###
#########################################################

def psi_DL(r_xy,phi,z,l,p,lam):
    result = bessel_Jn(np.abs(l), np.sqrt(lam-p**2) * r_xy)*np.exp(1j*(l*phi+p*z))
    return result

def dpsi_DL_dr(r_xy,phi,z,l,p,lam):
    if l==0:
        result = - np.sqrt(lam-p**2) * bessel_Jn(1, np.sqrt(lam-p**2) * r_xy) * np.exp(1j*(l*phi+p*z))
    else:
        result = 0.5 * np.sqrt(lam-p**2) * ( bessel_Jn(np.abs(l)-1, np.sqrt(lam-p**2) * r_xy) - bessel_Jn(np.abs(l)+1, np.sqrt(lam-p**2) * r_xy) ) * np.exp(1j*(l*phi+p*z))
    
    if debug>3:
        fd_dr = (psi_DL(r_xy+0.001,phi,z,l,p,lam) - psi_DL(r_xy,phi,z,l,p,lam) ) / 0.001
        print("FD check psi_DL_dr:")
        print(result[2:5])
        print(fd_dr[2:5])
    
    return result

def dpsi_DL_dphi(r_xy,phi,z,l,p,lam):
    return 1j * l * psi_DL(r_xy,phi,z,l,p,lam)

def dpsi_DL_dz(r_xy,phi,z,l,p,lam):
    return 1j * p * psi_DL(r_xy,phi,z,l,p,lam)




##################################################################
### psi basis and derivatives for Magnetic Dirichlet Laplacian ###
##################################################################

def psi_MDL(r_xy,phi,z,l,p,lam,B):
    flux = 0.5*B*r_xy**2
    a = 0.5 * (l + np.abs(l) + 1 - (lam - p**2) / B )
    b = np.abs(l) + 1
    return np.exp(-0.5*flux) * flux**(0.5*np.abs(l)) * hyperg_1F1(a,b,flux)*np.exp(1j*(l*phi+p*z))
    
def dpsi_MDL_dr(r_xy,phi,z,l,p,lam,B):
    flux = 0.5*B*r_xy**2
    a = 0.5 * (l + np.abs(l) + 1 - (lam - p**2) / B )
    b = np.abs(l) + 1
    exp_part = np.exp(-0.5*flux) 
    kummer_part = hyperg_1F1(a,b,flux)
    kummer_part_drv = (a/b) * hyperg_1F1(a+1,b+1,flux)
    if l == 0:
        radial_part = -0.5* kummer_part +  kummer_part_drv
    else:
        flux_l2_1 = flux**(0.5*np.abs(l)-1.0) 
        flux_l2   = flux*flux_l2_1
        radial_part = -0.5* flux_l2 * kummer_part + 0.5*np.abs(l) * flux_l2_1 * kummer_part + flux_l2 * kummer_part_drv         # mult rule: exp deriv + polynomial deriv + kummer deriv
    
    result = radial_part * B * r_xy * exp_part * np.exp(1j*(l*phi+p*z))             # B*r is chain rule derivative of flux=Br^2/2
    
    if debug>3:
        fd_dr = (psi_MDL(r_xy+0.001,phi,z,l,p,lam,B) - psi_MDL(r_xy,phi,z,l,p,lam,B) ) / 0.001
        print("FD check psi_MDL_dr: l=" +str(l) )
        print(result[2:5])
        print(fd_dr[2:5])
    
    return result

def dpsi_MDL_dphi(r_xy,phi,z,l,p,lam,B):
    return 1j * l * psi_MDL(r_xy,phi,z,l,p,lam,B)

def dpsi_MDL_dz(r_xy,phi,z,l,p,lam,B):
    return 1j * p * psi_MDL(r_xy,phi,z,l,p,lam,B)


























###########################################
### Golden ratio search implementations ###
###########################################

#   Golden ratio search for minimum in interval 
#   up to tolerance
def gr_min_search(f, interval, tol):
    gr = (np.sqrt(5) + 1) / 2;
    a = interval[0];
    b = interval[1];
    
    c = b - (b - a) / gr;
    d = a + (b - a) / gr;
    f_c = f(c)
    f_d = f(d)
    while np.abs(b - a) > tol:
        if f_c < f_d:
            b = d;
            d = c;
            c = b - (b - a) / gr;
            f_d = f_c
            f_c = f(c)
        else:
            a = c;
            c = d;
            d = a + (b - a) / gr; 
            f_c = f_d
            f_d = f(d)

    minimum = (b + a) / 2;

    return minimum;


#   Golden ratio search for maximum in interval 
#   up to tolerance
def gr_max_search(f, interval, tol):
    gr = (np.sqrt(5) + 1) / 2;
    a = interval[0];
    b = interval[1];
    
    c = b - (b - a) / gr;
    d = a + (b - a) / gr;
    f_c = f(c)
    f_d = f(d)
    while np.abs(b - a) > tol:
        if f_c > f_d:
            b = d;
        else:
            a = c;

        c = b - (b - a) / gr;
        d = a + (b - a) / gr;

    maximum = (b + a) / 2;

    return maximum;








###########################################################################
##    Read/Write functions

def write_to_file(filename,c,sum_n,E_crit):
    file_out_ab = filename + "_c.txt"
    file_out_val = filename + "_val.txt"

    shape_c = np.shape(c)

    # write a, b coefficients to file
    f_c = open(file_out_ab,'a')
    s = ""
    for i in range(len(c)-1):
        s = s+str(c[i])+", "
    s=s+str(c[-1])
    f_c.write(s+'\n')
    f_c.close()

    # write objective function values to file
    f_val = open(file_out_val,'a')
    s = str(sum_n)+"; "
    for i in range(len(E_crit)-1):
        s = s+str(E_crit[i])+", "
    s=s+str(E_crit[-1])
    f_val.write(s+'\n')
    f_val.close()


def read_from_file(filename, line_number):
    f_c = open(filename,'r')
    alllines = f_c.readlines()

    c_strings = alllines[line_number].strip().split(',')
    c = np.zeros((1,len(c_strings)),dtype=float)

    for i in range(len(c_strings)):
        c[0,i] = float(c_strings[i])

    f_c.close()

    return c

# read values and ignore ; and ,
def read_from_file_val(filename, line_number):
    f_c = open(filename,'r')
    alllines = f_c.readlines()
    
    numbers_string = ""
    c_strings = alllines[line_number].strip().split(';')
    
    objval = float(c_strings[0].strip())    
    numbers_string_list = c_strings[1].strip().split(',')
    a = np.zeros((len(numbers_string_list),),dtype=float)
    
    for k in range(len(numbers_string_list)):                        # read coefficient vectors
        a[k] = float(numbers_string_list[k])

    f_c.close()

    return objval , a



def optimize_d_direction(d):
    def f(x):
        return -np.min(np.dot(d.T,x))/np.sqrt(np.dot(x.T,x))        # -min, so that points in gradients' direction
    
    m = np.shape(d)[0]
    d_opt = np.zeros((1,m))
    f_opt = 1000.0

    for k in range(100):
        x0 = np.random.rand(1,m)
        res = scipy.optimize.minimize(f, x0, tol=1e-6)
        d_opt_temp = np.array(res.x)[np.newaxis]
        d_opt_temp = d_opt_temp/np.linalg.norm(d_opt_temp)
        f_opt_temp = f(d_opt_temp.T)
        #print(f_opt_temp)
        if f_opt_temp < f_opt:
            f_opt = f_opt_temp
            d_opt = d_opt_temp
            
    print("final alignment value: ")
    print(f_opt)
    
    return d_opt



## optimize direction within linear combinations of gradients
def optimize_d_direction_combination(d):
    dd_mat = np.dot(d.T,d)
    
    def f(alpha):
        return -np.min(np.dot(dd_mat,alpha))/np.linalg.norm(np.dot(d,alpha))        # -min, so that points in gradients' direction
    
    m = np.shape(d)[0]
    n_d = np.shape(d)[1]
    d_opt = np.zeros((1,m))
    f_opt = 1000.0

    for k in range(100):
        alpha0 = np.random.rand(1,n_d)
        res = scipy.optimize.minimize(f, alpha0, tol=1e-8)
        alpha_opt_temp = np.array(res.x)
        d_opt_temp     = np.dot(d,alpha_opt_temp)
        d_opt_temp     = d_opt_temp/np.linalg.norm(d_opt_temp)
        f_opt_temp     = f(alpha_opt_temp)
        #print(f_opt_temp)
        if f_opt_temp < f_opt:
            f_opt = f_opt_temp
            d_opt = d_opt_temp
            alpha_opt = alpha_opt_temp
            
    #print("final alignment value: ")
    #print(f_opt)
    
    return d_opt, f_opt



###########################################################################

# evaluate spherical harmonics in (theta, phi) (len(theta) = len(phi)) and the theta, phi derivatives
# for all spherical harmonics with index pairs (l, m) (len(l) = len(m))
# returns a matrix where angular dimension is 0, index dimension is 1

def Y_lm(l,m,theta,phi):
    L,Theta = np.meshgrid(l, theta)
    M,Phi = np.meshgrid(m, phi)

    Y_lm_ = np.zeros( np.shape(L) )

    Y_lm_[M>0]  = np.sqrt(2) * np.real(sph_harm(M[M>0],  L[M>0],  Phi[M>0],  Theta[M>0]))
    Y_lm_[M==0] =              np.real(sph_harm(M[M==0], L[M==0], Phi[M==0], Theta[M==0]))
    Y_lm_[M<0]  = np.sqrt(2) * np.imag(sph_harm(np.abs(M[M<0]),  L[M<0],  Phi[M<0],  Theta[M<0]))

    #Y_lm_ = np.reshape(Y_lm_, (len(theta),len(l)) )       # does nothing
       
    return Y_lm_

# first derivatives 

def dtheta_Y_lm(l,m,theta,phi):
    L,Theta = np.meshgrid(l, theta)
    M,Phi = np.meshgrid(m, phi)

    # temp 
    absM=np.abs(M)
    Y_lm_temp    = - 0.5 * ( np.sqrt((L+absM) * (L-absM+1))   * np.exp(1j*Phi)   * sph_harm(absM-1,  L,  Phi,  Theta ) - \
                             np.sqrt((L-absM) * (L+absM+1))   * np.exp(-1j*Phi)  * sph_harm(absM+1,  L,  Phi,  Theta )  )
    Y_lm_temp[M==L]  = - 0.5 * ( np.sqrt((L[M==L]+absM[M==L])   * (L[M==L]-absM[M==L]+1))    * np.exp(1j*Phi[M==L])   * sph_harm(absM[M==L]-1,  L[M==L],  Phi[M==L],  Theta[M==L] ) ) 
    Y_lm_temp[M==-L] = - 0.5 * ( np.sqrt((L[M==-L]+absM[M==-L]) * (L[M==-L]-absM[M==-L]+1))  * np.exp(1j*Phi[M==-L])  * sph_harm(absM[M==-L]-1,  L[M==-L],  Phi[M==-L],  Theta[M==-L] ) ) 
    Y_lm_temp[np.logical_and(M==0,L==0)] = 0.0

    Y_lm_temp2 = np.zeros(np.shape(Y_lm_temp), dtype=float)
    Y_lm_temp2[M>0]  = np.sqrt(2) * np.real(Y_lm_temp[M>0])
    Y_lm_temp2[M==0] =              np.real(Y_lm_temp[M==0])
    Y_lm_temp2[M<0]  = np.sqrt(2) * np.imag(Y_lm_temp[M<0])

    # first implementation
    #Y_lm_ = np.zeros( np.shape(L) )
    #Y_lm_[M>0]   = -np.sqrt(2) * 0.5 * np.real(np.sqrt((L[M>0]+M[M>0]) * (L[M>0]-M[M>0]+1))   * np.exp(1j*Phi[M>0])  * sph_harm(M[M>0]-1,  L[M>0],  Phi[M>0],  Theta[M>0] )                             - np.sqrt((L[M>0]-M[M>0])   * (L[M>0]+M[M>0]+1))   * np.exp(-1j*Phi[M>0])  * sph_harm(M[M>0]+1,  L[M>0],  Phi[M>0],  Theta[M>0] )  )
    #Y_lm_[M==0]  = -             0.5 * np.real(np.sqrt((L[M==0]+M[M==0]) * (L[M==0]-M[M==0]+1))   * np.exp(1j*Phi[M==0])  * sph_harm(M[M==0]-1,  L[M==0],  Phi[M==0],  Theta[M==0] )                    - np.sqrt((L[M==0]-M[M==0])   * (L[M==0]+M[M==0]+1))   * np.exp(-1j*Phi[M==0])  * sph_harm(M[M==0]+1,  L[M==0],  Phi[M==0],  Theta[M==0] )  )
    #Y_lm_[M<0]   = -np.sqrt(2) * 0.5 * np.imag(np.sqrt((L[M<0]+np.abs(M[M<0])) * (L[M<0]-np.abs(M[M<0])+1))   * np.exp(1j*Phi[M<0])  * sph_harm(np.abs(M[M<0])-1,  L[M<0],  Phi[M<0],  Theta[M<0] )     - np.sqrt((L[M<0]-np.abs(M[M<0]))   * (L[M<0]+np.abs(M[M<0])+1))   * np.exp(-1j*Phi[M<0])  * sph_harm(np.abs(M[M<0])+1,  L[M<0],  Phi[M<0],  Theta[M<0] )  )
    #Y_lm_[M==L]  = -np.sqrt(2) * 0.5 * np.real(np.sqrt((L[M==L]+M[M==L]) * (L[M==L]-M[M==L]+1))   * np.exp(1j*Phi[M==L])  * sph_harm(M[M==L]-1,  L[M==L],  Phi[M==L],  Theta[M==L] ) ) #- np.sqrt((L[M==L]-M[M==L])   * (L[M==L]+M[M==L]+1))   * np.exp(-1j*Phi[M==L])  * sph_harm(M[M==L]+1,  L[M==L],  Phi[M==L],  Theta[M==L] )  )
    #Y_lm_[M==-L] = -np.sqrt(2) * 0.5 * np.imag(np.sqrt((L[M==-L]+np.abs(M[M==-L])) * (L[M==-L]-np.abs(M[M==-L])+1))   * np.exp(1j*Phi[M==-L])  * sph_harm(np.abs(M[M==-L])-1,  L[M==-L],  Phi[M==-L],  Theta[M==-L] ) ) # - np.sqrt((L[M==-L]-np.abs(M[M==-L]))   * (L[M==-L]+np.abs(M[M==-L])+1))   * np.exp(-1j*Phi[M==-L])  * sph_harm(np.abs(M[M==-L])+1,  L[M==-L],  Phi[M==-L],  Theta[M==-L] )  ) # +
    #Y_lm_[np.logical_and(M==0,L==0)] = 0.0

    #print("dtheta - new:")
    #print(np.max(np.abs(Y_lm_-Y_lm_temp2)))

    # Wolfram alpha formula for derivative
    #Y_lm_2 = np.zeros( np.shape(L) )
    #Y_lm_2[M>0]   = np.sqrt(2) * np.real(M[M>0]/np.tan(Theta[M>0])     * sph_harm(M[M>0],   L[M>0],   Phi[M>0],   Theta[M>0]    ) + np.sqrt((L[M>0]-M[M>0])   * (L[M>0]+M[M>0]+1))   * np.exp(-1j*Phi[M>0])  * sph_harm(M[M>0]+1,  L[M>0],  Phi[M>0],  Theta[M>0] )  )
    #Y_lm_2[M==L]  = np.sqrt(2) * np.real(M[M==L]/np.tan(Theta[M==L]) * sph_harm(M[M==L],  L[M==L],  Phi[M==L],  Theta[M==L])  )
    #Y_lm_2[M==0]  =              np.real(M[M==0]/np.tan(Theta[M==0])   * sph_harm(M[M==0],  L[M==0],  Phi[M==0],  Theta[M==0]   ) + np.sqrt((L[M==0]-M[M==0]) * (L[M==0]+M[M==0]+1)) * np.exp(-1j*Phi[M==0]) * sph_harm(M[M==0]+1, L[M==0], Phi[M==0], Theta[M==0])  )
    #Y_lm_2[M<0]   = np.sqrt(2) * np.imag(np.abs(np.abs(M[M<0]))/np.tan(Theta[M<0])     * sph_harm(np.abs(np.abs(M[M<0])),   L[M<0],   Phi[M<0],   Theta[M<0]    ) + np.sqrt((L[M<0]-np.abs(np.abs(M[M<0])))   * (L[M<0]+np.abs(np.abs(M[M<0]))+1))   * np.exp(-1j*Phi[M<0])  * sph_harm(np.abs(M[M<0])+1,  L[M<0],  Phi[M<0],  Theta[M<0] )  )
    #Y_lm_2[M==-L] = np.sqrt(2) * np.imag(np.abs(M[M==-L])/np.tan(Theta[M==-L]) * sph_harm(np.abs(M[M==-L]), L[M==-L], Phi[M==-L], Theta[M==-L]  ) ) #+ np.sqrt((L[M==-L]-M[M==-L])   * (L[M==-L]+M[M==-L]+1))   * np.exp(-1j*Phi[M==-L])  * sph_harm(M[M==-L]+1,  L[M==-L],  Phi[M==-L],  Theta[M==-L] )  )   
    
    #Y_lm_[np.logical_and(M==0,L==0)] = 0.0        # Y_00 = const. -> derivative is zero
    #Y_lm_ = np.reshape(Y_lm_, (len(theta),len(l)) )
    
    #Y_lm_2[np.logical_and(M==0,L==0)] = 0.0        # Y_00 = const. -> derivative is zero
    #Y_lm_2 = np.reshape(Y_lm_2, (len(theta),len(l)) )
    
    #Y_lm_[np.isnan(Y_lm_)] = 0.0

    # finite difference test
    #dh = 0.00001
    #Y_lm_2 = np.zeros( np.shape(L) )
    #Y_lm_2 = (Y_lm(l,m,theta+dh,phi) - Y_lm(l,m,theta-dh,phi))/(2*dh)
    #print("dtheta:")
    #print(Y_lm_temp2[:10])
    #print(np.max(np.abs(Y_lm_temp2-Y_lm_2)))
    #print(Y_lm_2[:10])
    #print(L[:10])
    #print(M[:10])
    
    return Y_lm_temp2

def dphi_Y_lm(l,m,theta,phi):
    L, Theta = np.meshgrid(l, theta)
    M, Phi   = np.meshgrid(m, phi)

    Y_lm_ = np.zeros( np.shape(L) )

    Y_lm_[M>0]  = np.sqrt(2) * np.real( 1j*M[M>0]  * sph_harm(M[M>0],  L[M>0],  Phi[M>0],  Theta[M>0])  )
    Y_lm_[M==0] =              np.real( 1j*M[M==0] * sph_harm(M[M==0], L[M==0], Phi[M==0], Theta[M==0]) )
    Y_lm_[M<0]  = np.sqrt(2) * np.imag( 1j*np.abs(M[M<0])  * sph_harm(np.abs(M[M<0]),  L[M<0],  Phi[M<0],  Theta[M<0])  )
    
    #Y_lm_ = np.reshape(Y_lm_, (len(theta),len(l)) )

    # finite difference test
    #dh = 0.00001
    #Y_lm_2 = np.zeros( np.shape(L) )
    #Y_lm_2 = (Y_lm(l,m,theta,phi+dh) - Y_lm(l,m,theta,phi-dh))/(2*dh)
    #print("dphi:")
    #print(np.max(np.abs(Y_lm_-Y_lm_2)))
    
    return Y_lm_

# second derivatives
##### STILL UNDER DEVELOPMENT #####
def dtheta2_Y_lm(l,m,theta,phi):
    L,Theta = np.meshgrid(l, theta)
    M,Phi = np.meshgrid(m, phi)

    # temp 
    absM=np.abs(M)
    Y_lm_temp    = 0.25 * ( np.sqrt((L+absM) * (L-absM+1) * (L+absM-1) * (L-absM+2))   * np.exp(2*1j*Phi)   * sph_harm(absM-2,  L,  Phi,  Theta ) + \
                            np.sqrt((L-absM) * (L+absM+1) * (L-absM-1) * (L+absM+2))   * np.exp(-2*1j*Phi)  * sph_harm(absM+2,  L,  Phi,  Theta ) - \
                            ((L+absM) * (L-absM+1) + (L-absM) * (L+absM+1))   * sph_harm(absM,  L,  Phi,  Theta )  )  

    Y_lm_temp[M==L-1]  = 0.25 * ( np.sqrt((L[M==L-1]+M[M==L-1]) * (L[M==L-1]-M[M==L-1]+1) * (L[M==L-1]+M[M==L-1]-1) * (L[M==L-1]-M[M==L-1]+2))                       * np.exp(2*1j*Phi[M==L-1])   * sph_harm(M[M==L-1]-2,  L[M==L-1],  Phi[M==L-1],  Theta[M==L-1] ) - \
                                                ((L[M==L-1]+M[M==L-1]) * (L[M==L-1]-M[M==L-1]+1) + (L[M==L-1]-M[M==L-1]) * (L[M==L-1]+M[M==L-1]+1))                           * sph_harm(M[M==L-1],  L[M==L-1],  Phi[M==L-1],  Theta[M==L-1] ))
    Y_lm_temp[M==-L+1] = 0.25 * ( np.sqrt((L[M==-L+1]+absM[M==-L+1]) * (L[M==-L+1]-absM[M==-L+1]+1) * (L[M==-L+1]+absM[M==-L+1]-1) * (L[M==-L+1]-absM[M==-L+1]+2))   * np.exp(2*1j*Phi[M==-L+1])   * sph_harm(absM[M==-L+1]-2,  L[M==-L+1],  Phi[M==-L+1],  Theta[M==-L+1] ) - \
                                                ((L[M==-L+1]+absM[M==-L+1]) * (L[M==-L+1]-absM[M==-L+1]+1) + (L[M==-L+1]-absM[M==-L+1]) * (L[M==-L+1]+absM[M==-L+1]+1))       * sph_harm(absM[M==-L+1],  L[M==-L+1],  Phi[M==-L+1],  Theta[M==-L+1] ))
    
    Y_lm_temp[M==L]    = 0.25 * ( np.sqrt((L[M==L]+M[M==L]) * (L[M==L]-M[M==L]+1) * (L[M==L]+M[M==L]-1) * (L[M==L]-M[M==L]+2))   * np.exp(2*1j*Phi[M==L])   * sph_harm(M[M==L]-2,  L[M==L],  Phi[M==L],  Theta[M==L] ) - \
                                                (L[M==L]+M[M==L]) * (L[M==L]-M[M==L]+1)              * sph_harm(M[M==L],  L[M==L],  Phi[M==L],  Theta[M==L] ))
    Y_lm_temp[M==-L]   = 0.25 * ( np.sqrt((L[M==-L]+absM[M==-L]) * (L[M==-L]-absM[M==-L]+1) * (L[M==-L]+absM[M==-L]-1) * (L[M==-L]-absM[M==-L]+2))   * np.exp(2*1j*Phi[M==-L])   * sph_harm(absM[M==-L]-2,  L[M==-L],  Phi[M==-L],  Theta[M==-L] ) - \
                                                (L[M==-L]+absM[M==-L]) * (L[M==-L]-absM[M==-L]+1)    * sph_harm(absM[M==-L],  L[M==-L],  Phi[M==-L],  Theta[M==-L] ))
    Y_lm_temp[np.logical_and(M==0,L==0)] = 0.0        # Y_00 = const. -> derivative is zero
    L1M0 = np.logical_and(M==0,L==1)
    Y_lm_temp[L1M0] = - sph_harm(M[L1M0],  L[L1M0],  Phi[L1M0],  Theta[L1M0] )

    Y_lm_temp2 = np.zeros(np.shape(Y_lm_temp), dtype=float)
    Y_lm_temp2[M>0]  = np.sqrt(2) * np.real(Y_lm_temp[M>0])
    Y_lm_temp2[M==0] =              np.real(Y_lm_temp[M==0])
    Y_lm_temp2[M<0]  = np.sqrt(2) * np.imag(Y_lm_temp[M<0])

    #first implementation (equivalent to temp)
    #Y_lm_ = np.zeros( np.shape(L) )
    #Y_lm_[M>0]   = np.sqrt(2) * 0.25 * np.real( np.sqrt((L[M>0]+M[M>0]) * (L[M>0]-M[M>0]+1) * (L[M>0]+M[M>0]-1) * (L[M>0]-M[M>0]+2))   * np.exp(2*1j*Phi[M>0])   * sph_harm(M[M>0]-2,  L[M>0],  Phi[M>0],  Theta[M>0] ) + \
    #                                            np.sqrt((L[M>0]-M[M>0]) * (L[M>0]+M[M>0]+1) * (L[M>0]-M[M>0]-1) * (L[M>0]+M[M>0]+2))   * np.exp(-2*1j*Phi[M>0])  * sph_harm(M[M>0]+2,  L[M>0],  Phi[M>0],  Theta[M>0] ) - \
    #                                            ((L[M>0]+M[M>0]) * (L[M>0]-M[M>0]+1) + (L[M>0]-M[M>0]) * (L[M>0]+M[M>0]+1))   * sph_harm(M[M>0],  L[M>0],  Phi[M>0],  Theta[M>0] ))
    #Y_lm_[M<0]   = np.sqrt(2) * 0.25 * np.imag( np.sqrt((L[M<0]+np.abs(M[M<0])) * (L[M<0]-np.abs(M[M<0])+1) * (L[M<0]+np.abs(M[M<0])-1) * (L[M<0]-np.abs(M[M<0])+2))   * np.exp(2*1j*Phi[M<0])   * sph_harm(np.abs(M[M<0])-2,  L[M<0],  Phi[M<0],  Theta[M<0] ) + \
    #                                            np.sqrt((L[M<0]-np.abs(M[M<0])) * (L[M<0]+np.abs(M[M<0])+1) * (L[M<0]-np.abs(M[M<0])-1) * (L[M<0]+np.abs(M[M<0])+2))   * np.exp(-2*1j*Phi[M<0])  * sph_harm(np.abs(M[M<0])+2,  L[M<0],  Phi[M<0],  Theta[M<0] ) - \
    #                                            ((L[M<0]+np.abs(M[M<0])) * (L[M<0]-np.abs(M[M<0])+1) + (L[M<0]-np.abs(M[M<0])) * (L[M<0]+np.abs(M[M<0])+1))   * sph_harm(np.abs(M[M<0]),  L[M<0],  Phi[M<0],  Theta[M<0] ))
    #Y_lm_[M==L-1]  = np.sqrt(2) * 0.25 * np.real( np.sqrt((L[M==L-1]+M[M==L-1]) * (L[M==L-1]-M[M==L-1]+1) * (L[M==L-1]+M[M==L-1]-1) * (L[M==L-1]-M[M==L-1]+2))   * np.exp(2*1j*Phi[M==L-1])   * sph_harm(M[M==L-1]-2,  L[M==L-1],  Phi[M==L-1],  Theta[M==L-1] ) - \
    #                                            ((L[M==L-1]+M[M==L-1]) * (L[M==L-1]-M[M==L-1]+1) + (L[M==L-1]-M[M==L-1]) * (L[M==L-1]+M[M==L-1]+1))   * sph_harm(M[M==L-1],  L[M==L-1],  Phi[M==L-1],  Theta[M==L-1] ))
    #Y_lm_[M==-L+1] = np.sqrt(2) * 0.25 * np.imag( np.sqrt((L[M==-L+1]+np.abs(M[M==-L+1])) * (L[M==-L+1]-np.abs(M[M==-L+1])+1) * (L[M==-L+1]+np.abs(M[M==-L+1])-1) * (L[M==-L+1]-np.abs(M[M==-L+1])+2))   * np.exp(2*1j*Phi[M==-L+1])   * sph_harm(np.abs(M[M==-L+1])-2,  L[M==-L+1],  Phi[M==-L+1],  Theta[M==-L+1] ) - \
    #                                            ((L[M==-L+1]+np.abs(M[M==-L+1])) * (L[M==-L+1]-np.abs(M[M==-L+1])+1) + (L[M==-L+1]-np.abs(M[M==-L+1])) * (L[M==-L+1]+np.abs(M[M==-L+1])+1))   * sph_harm(np.abs(M[M==-L+1]),  L[M==-L+1],  Phi[M==-L+1],  Theta[M==-L+1] ))
    #Y_lm_[M==L]  = np.sqrt(2) * 0.25 * np.real( np.sqrt((L[M==L]+M[M==L]) * (L[M==L]-M[M==L]+1) * (L[M==L]+M[M==L]-1) * (L[M==L]-M[M==L]+2))   * np.exp(2*1j*Phi[M==L])   * sph_harm(M[M==L]-2,  L[M==L],  Phi[M==L],  Theta[M==L] ) - \
    #                                            (L[M==L]+M[M==L]) * (L[M==L]-M[M==L]+1)    * sph_harm(M[M==L],  L[M==L],  Phi[M==L],  Theta[M==L] ))
    #Y_lm_[M==-L] = np.sqrt(2) * 0.25 * np.imag( np.sqrt((L[M==-L]+np.abs(M[M==-L])) * (L[M==-L]-np.abs(M[M==-L])+1) * (L[M==-L]+np.abs(M[M==-L])-1) * (L[M==-L]-np.abs(M[M==-L])+2))   * np.exp(2*1j*Phi[M==-L])   * sph_harm(np.abs(M[M==-L])-2,  L[M==-L],  Phi[M==-L],  Theta[M==-L] ) - \
    #                                            (L[M==-L]+np.abs(M[M==-L])) * (L[M==-L]-np.abs(M[M==-L])+1)   * sph_harm(np.abs(M[M==-L]),  L[M==-L],  Phi[M==-L],  Theta[M==-L] ))
    #Y_lm_[M==0]  =              0.25 * np.real( np.sqrt((L[M==0]+M[M==0]) * (L[M==0]-M[M==0]+1) * (L[M==0]+M[M==0]-1) * (L[M==0]-M[M==0]+2))   * np.exp(2*1j*Phi[M==0])   * sph_harm(M[M==0]-2,  L[M==0],  Phi[M==0],  Theta[M==0] ) + \
    #                                            np.sqrt((L[M==0]-M[M==0]) * (L[M==0]+M[M==0]+1) * (L[M==0]-M[M==0]-1) * (L[M==0]+M[M==0]+2))   * np.exp(-2*1j*Phi[M==0])  * sph_harm(M[M==0]+2,  L[M==0],  Phi[M==0],  Theta[M==0] ) - \
    #                                            ((L[M==0]+M[M==0]) * (L[M==0]-M[M==0]+1) + (L[M==0]-M[M==0]) * (L[M==0]+M[M==0]+1))   * sph_harm(M[M==0],  L[M==0],  Phi[M==0],  Theta[M==0] ))
    #Y_lm_[np.logical_and(M==0,L==0)] = 0.0        # Y_00 = const. -> derivative is zero
    #L1M0 = np.logical_and(M==0,L==1)
    #Y_lm_[L1M0] = - sph_harm(M[L1M0],  L[L1M0],  Phi[L1M0],  Theta[L1M0] )    
    #Y_lm_[np.isnan(Y_lm_)] = 0.0

    # finite difference test
    #dh = 0.00001
    #Y_lm_2 = np.zeros( np.shape(L) )
    #Y_lm_2 = (Y_lm(l,m,theta+dh,phi) - 2*Y_lm(l,m,theta,phi) + Y_lm(l,m,theta-dh,phi))/dh**2
    #print("dtheta2:")
    #print(np.max(np.abs(Y_lm_-Y_lm_temp2)))
    #print(np.max(np.abs(Y_lm_-Y_lm_2)))
    #print(np.max(np.abs(Y_lm_temp2-Y_lm_2)))
    #print("-----")
    #print(Y_lm_[:4])
    #print("-----")
    #print(Y_lm_temp2[:4])
    #print("-----")
    #print(Y_lm_2[:4])
    #print("-----")
    
    return Y_lm_temp2

def dphidtheta_Y_lm(l,m,theta,phi):
    L,Theta = np.meshgrid(l, theta)
    M,Phi = np.meshgrid(m, phi)

    # temp 
    absM=np.abs(M)
    Y_lm_temp    = - 0.5 * 1j*absM * ( np.sqrt((L+absM) * (L-absM+1))   * np.exp(1j*Phi)   * sph_harm(absM-1,  L,  Phi,  Theta ) - \
                             np.sqrt((L-absM) * (L+absM+1))   * np.exp(-1j*Phi)  * sph_harm(absM+1,  L,  Phi,  Theta )  )
    Y_lm_temp[M==L]  = - 0.5 * 1j*absM[M==L] * ( np.sqrt((L[M==L]+absM[M==L])   * (L[M==L]-absM[M==L]+1))    * np.exp(1j*Phi[M==L])   * sph_harm(absM[M==L]-1,  L[M==L],  Phi[M==L],  Theta[M==L] ) ) 
    Y_lm_temp[M==-L] = - 0.5 * 1j*absM[M==-L] * ( np.sqrt((L[M==-L]+absM[M==-L]) * (L[M==-L]-absM[M==-L]+1))  * np.exp(1j*Phi[M==-L])  * sph_harm(absM[M==-L]-1,  L[M==-L],  Phi[M==-L],  Theta[M==-L] ) ) 
    Y_lm_temp[np.logical_and(M==0,L==0)] = 0.0

    Y_lm_temp2 = np.zeros(np.shape(Y_lm_temp), dtype=float)
    Y_lm_temp2[M>0]  = np.sqrt(2) * np.real(Y_lm_temp[M>0])
    Y_lm_temp2[M==0] =              np.real(Y_lm_temp[M==0])
    Y_lm_temp2[M<0]  = np.sqrt(2) * np.imag(Y_lm_temp[M<0])

    #first implementation (wrong)
    #Y_lm_ = np.zeros( np.shape(L) )
    #Y_lm_[M>0]   = -np.sqrt(2) * 0.5 * np.real(np.sqrt((L[M>0]+M[M>0]) * (L[M>0]-M[M>0]+1))   * np.exp(1j*Phi[M>0]) * 1j*(M[M>0]-1) * sph_harm(M[M>0]-1,  L[M>0],  Phi[M>0],  Theta[M>0] ) + np.sqrt((L[M>0]-M[M>0])   * (L[M>0]+M[M>0]+1))   * np.exp(-1j*Phi[M>0]) * 1j*(M[M>0]+1) * sph_harm(M[M>0]+1,  L[M>0],  Phi[M>0],  Theta[M>0] )  )
    #Y_lm_[M==0]  = -             0.5 * np.real(np.sqrt((L[M==0]+M[M==0]) * (L[M==0]-M[M==0]+1))   * np.exp(1j*Phi[M==0]) * 1j*(M[M==0]-1)  * sph_harm(M[M==0]-1,  L[M==0],  Phi[M==0],  Theta[M==0] ) + np.sqrt((L[M==0]-M[M==0])   * (L[M==0]+M[M==0]+1))   * np.exp(-1j*Phi[M==0]) * 1j*(M[M==0]+1) * sph_harm(M[M==0]+1,  L[M==0],  Phi[M==0],  Theta[M==0] )  )
    #Y_lm_[M<0]   = -np.sqrt(2) * 0.5 * np.imag(np.sqrt((L[M<0]+np.abs(M[M<0])) * (L[M<0]-np.abs(M[M<0])+1))   * np.exp(1j*Phi[M<0]) * 1j*(np.abs(M[M<0])-1) * sph_harm(np.abs(M[M<0])-1,  L[M<0],  Phi[M<0],  Theta[M<0] ) + np.sqrt((L[M<0]-np.abs(M[M<0]))   * (L[M<0]+np.abs(M[M<0])+1))   * np.exp(-1j*Phi[M<0]) * 1j*(np.abs(M[M<0])+1) * sph_harm(np.abs(M[M<0])+1,  L[M<0],  Phi[M<0],  Theta[M<0] )  )
    #Y_lm_[M==L]  = -np.sqrt(2) * 0.5 * np.real(np.sqrt((L[M==L]+M[M==L]) * (L[M==L]-M[M==L]+1))   * np.exp(1j*Phi[M==L]) * 1j*(M[M==L]-1) * sph_harm(M[M==L]-1,  L[M==L],  Phi[M==L],  Theta[M==L] ) ) #+ np.sqrt((L[M==L]-M[M==L])   * (L[M==L]+M[M==L]+1))   * np.exp(-1j*Phi[M==L])  * sph_harm(M[M==L]+1,  L[M==L],  Phi[M==L],  Theta[M==L] )  )
    #Y_lm_[M==-L] = -np.sqrt(2) * 0.5 * np.imag(np.sqrt((L[M==-L]+np.abs(M[M==-L])) * (L[M==-L]-np.abs(M[M==-L])+1))   * np.exp(1j*Phi[M==-L]) * 1j*(np.abs(M[M==-L])-1) * sph_harm(np.abs(M[M==-L])-1,  L[M==-L],  Phi[M==-L],  Theta[M==-L] ) ) #np.sqrt((L[M==-L]-np.abs(M[M==-L]))   * (L[M==-L]+np.abs(M[M==-L])+1))   * np.exp(-1j*Phi[M==-L])  * sph_harm(np.abs(M[M==-L])+1,  L[M==-L],  Phi[M==-L],  Theta[M==-L] )  ) # +
    #Y_lm_[np.logical_and(M==0,L==0)] = 0.0        # Y_00 = const. -> derivative is zero    
    #Y_lm_[np.isnan(Y_lm_)] = 0.0

    # finite difference test
    #dh = 0.00001
    #Y_lm_2 = np.zeros( np.shape(L) )
    #Y_lm_2 = (Y_lm(l,m,theta+dh,phi+dh) - Y_lm(l,m,theta-dh,phi+dh) - Y_lm(l,m,theta+dh,phi-dh) + Y_lm(l,m,theta-dh,phi-dh))/(2*dh)**2
    #print("dphidtheta:")
    #print(np.max(np.abs(Y_lm_-Y_lm_temp2)))
    #print(np.max(np.abs(Y_lm_-Y_lm_2)))
    #print(np.max(np.abs(Y_lm_temp2-Y_lm_2)))
    #print("-----")
    #print(Y_lm_[:4])
    #print("-----")
    #print(Y_lm_temp2[:4])
    #print("-----")
    #print(Y_lm_2[:4])
    #print("-----")

    return Y_lm_temp2

def dphi2_Y_lm(l,m,theta,phi):
    L, Theta = np.meshgrid(l, theta)
    M, Phi   = np.meshgrid(m, phi)

    Y_lm_ = np.zeros( np.shape(L) )

    Y_lm_[M>0]  = np.sqrt(2) * np.real( -M[M>0]**2  * sph_harm(M[M>0],  L[M>0],  Phi[M>0],  Theta[M>0])  )
    Y_lm_[M==0] =              np.real( -M[M==0]**2 * sph_harm(M[M==0], L[M==0], Phi[M==0], Theta[M==0]) )
    Y_lm_[M<0]  = np.sqrt(2) * np.imag( -np.abs(M[M<0])**2  * sph_harm(np.abs(M[M<0]),  L[M<0],  Phi[M<0],  Theta[M<0])  )
    
    # finite difference test
    #dh = 0.00001
    #Y_lm_2 = np.zeros( np.shape(L) )
    #Y_lm_2 = (Y_lm(l,m,theta,phi+dh) - 2*Y_lm(l,m,theta,phi) + Y_lm(l,m,theta,phi-dh))/dh**2
    #print("dphi2:")
    #print(np.max(np.abs(Y_lm_-Y_lm_2)))
    #print("-----")
    #print(Y_lm_[:4])
    #print("-----")
    #print(Y_lm_2[:4])
    #print("-----")
    
    return Y_lm_




##############################################################################
############ Functions for colorful complex function plots. ##################
##############################################################################




def Hcomplex(z):# computes the hue corresponding to the complex number z
    H = np.angle(z) / (2*np.pi) + 1
    return np.mod(H, 1)


def domaincol_classic(w, s):#Classical domain coloring
    # w is the  array of values f(z)
    # s is the constant saturation
    
    def g(x):
        return (1- 1/(1+x**2))**0.2
    
    H = Hcomplex(w)
    S = s * np.ones(H.shape)
    V = g(np.absolute(w)**2)
    modul = np.absolute(w)
    V = (1.0-1.0/(1+modul**2))**0.2
    # the points mapped to infinity are colored with white; hsv_to_rgb(0, 0, 1)=(1, 1, 1)=white

    HSV = np.dstack((H, S, V))
    RGB = hsv_to_rgb(HSV)
    return RGB

def plot_complex_eigf(X,Y,Z,s=0.9):


    def matrixflip(m,d):
        myl = np.array(m)
        if d=='v': 
            return np.flip(myl, axis=0)
        elif d=='h':
            return np.flip(myl, axis=1)

    domc = domaincol_classic(Z, s)
    domc = matrixflip(domc,'v')
    
    x0 = np.min(X);  y0 = np.min(Y);
    x1 = np.max(X);  y1 = np.max(Y);
    plt.imshow(domc, extent=[x0, x1, y0, y1])
    plt.show()





### UNUSED IMPLEMENTATION OF 3D GREENSFUNCTION - NOT CONVERGING FAST ENOUGH !!! ###

def GreensFunctionLandau3D(x,y, lam , B, eps_add, n_max=10):
    # assumes x,y have dimesion (3,)
    
    rhoxy2 = (x[0]-y[0])**2 + (x[1]-y[1])**2
    absz = np.abs(x[2]-y[2])
    add= 0.0
    psum_full = 0.0+1j*0.0
    psum = 1.0
    n=0
    while np.abs(psum)> eps_add: # /max(np.abs(psum_full), 1.0) :
        psum = 0.0+1j*0.0
        while n<n_max: 
            kn = np.emath.sqrt( (2*n+1)*B - lam )
            add = np.exp(-kn * absz  ) / kn * scipy.special.laguerre(n)(0.5*B*rhoxy2)
            psum = psum + add
            n=n+1
            
        psum_full = psum_full + psum
        n_max = int(np.ceil(1.25*n_max))
        #print(n_max)
    psum_full = 0.25*B/np.pi * np.exp(-1j*0.5*B*(x[0]*y[1]-x[1]*y[0]) - 0.25*B*rhoxy2) * psum_full

    return psum_full

