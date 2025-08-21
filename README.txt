
##########################
###    MSSOPython3D    ###
##########################

MSSOPython3D: Magnetic Schrödinger Shape Optimization code in Python for 3D geometries
Author: MATTHIAS BAUR 
Contact: matthias.baur@mathematik.uni-stuttgart.de



#######################
###  Dependencies   ###
#######################

- NumPy, SciPy and matplotlib

- Mayavi, VTK (for plotting)

- This code uses the PyGSL Python wrapper package for GSL functions, in particular some special functions.
Link: https://github.com/pygsl/pygsl




#######################
###    Main code    ###
#######################

### base_functions.py ###

- contains all base functionality: 
  - Parameter class: set all parameters of the different routines here, also which eigenvalue to optimize and field strength B
    - self.operator is used to set the operator and method of eigenvalue computation:
      # DL         -    Dirichlet Laplacian via MFS
      # DL-MPS     -    Dirichlet via MPS
      # DL-MPSrot  -    Dirichlet Laplacian via MPS for rot. sym. domains and only lambda_1
      # MDL        -    Magnetic Dirichlet Laplacian via MFS (NOT IMPLEMENTED !!!)
      # MDL-MPS    -    Magnetic Dirichlet Laplacian via MPS
      # MDL-MPSrot -    Magnetic Dirichlet Laplacian via MPS for rot. sym. domains and only lambda_1  
  - Domain class: three-dimensional star-shaped with truncated spherical harmonics series for radial function
  - solving eigenvalue problem with METHOD OF PARTICULAR or FUNDAMENTAL SOLUTIONS (direct_problem(...))
    method is chosen by self.operator in Param class
  - gradient_descent based shape optimization (gradient_descent_optimization(...))
  - reading and writing domain coefficient/eigenvalue files

### plot_functions_mayavi.py ### 

- plot_domain_mayavi(...) plots a 3D render of a domain given by an array of parameters




    
#######################
### Example scripts ###
#######################

### script_optimize.py ### 

- an example script for gradient descent shape optimization. initial domains is specified by arbitrary hand-picked coefficients.
  the default settings lead to optimization of lambda_1 at B=20.0 and with MPS for eigenvalue computation (no symmetry assumed).
- runtime depends on machine, but should be a few minutes per iteration and total runtime until convergence should be 1-2 hours

### script_plot_mayavi.py ### 

- an example script for plotting domains
- when plotting "rot_" files with coefficients of axisymmetric domains, one should set 
      >  self.operator = "DL-MPSrot" or "MDL-MPSrot"
  in the Param class of base_functions.py to ensure that the coefficients are identified as belonging to an axisymmetric domain. 
  Otherwise there will pop up an error about array sizes when reading the coefficients.



######################
### Minimizer data ###
######################

### Folder "\min" ### 

- Folder "\lambda1":
  - contains all domain coefficient files (ending _c.txt) and corresponding eigenvalues (ending _val.txt) for the optimal ground state energies with various values of field strength B used for the plots of the paper
  - filenames starting with "rot_" were generated with axisymmetry constraint. 
