# K-determinant-optimization
In this project I describe a new high precision ab initio electronic structure method. This new method is based on minimizing the energy of the quantum system among all wave functions that can be represented as the sum of exactly K determinants. The minimization was performed using the BFGS algorithm. 
Method was validated via comparison of computations with K=1 with UHF energies for several systems.
Method was tested using 6-31G* basis set, atoms C-Ne and molecules H2O,HF,CH4 and NH3, and K=40 determinants. Computations for molecules were performed in experimental geometry.
For atoms carbon-neon method outperformed CCSD(T). For molecules method gave results close to CCSD(T) within 2-3 mHartree.
Method has polinomial complexity, which scales as O(K^3 X^10) where X is the system size, K is the number of deteminants.
This project did not use AI.



