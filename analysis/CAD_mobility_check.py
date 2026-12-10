#WHITE MODEL ALIGNED U JOINTS SYMMETRIC END EFFECTOR
from sympy import *
import numpy as np
from scipy.linalg import null_space
np.set_printoptions(precision=4,floatmode='fixed')

u_thetaA1 = np.array([-0.5, np.sqrt(3)/2,0])
u_thetaB1 = np.array([-0.5, np.sqrt(3)/2,0])
u_thetaC1 = np.array([-0.5, np.sqrt(3)/2,0])
u_phiC1 = np.array([0.8433, 0.4869, -0.2278])
u_thetaE1 = np.array([0.6886, 0.1606,-0.7071])

r_A1 = np.array([-65.359, -37.735, 20])
r_B1 = np.array([-114.4537, -66.0799, 61.0644])
r_C1 = np.array([-44.5324, -25.7108, 85.9966])
r_E1 = np.array([-38.95435, -9.08625, 113.96855])

b11 = np.cross(r_A1,u_thetaA1)
b21 = np.cross(r_B1,u_thetaB1)
b31 = np.cross(r_C1,u_thetaC1)
b41 = np.cross(r_C1,u_phiC1)
b51 = np.cross(r_E1,u_thetaE1)

U1 = np.vstack([
    u_thetaA1,
    u_thetaB1,
    u_thetaC1,
    u_phiC1,
    u_thetaE1
    ]
).T

B1 = np.vstack(
    [b11, b21, b31, b41, b51]
).T

J_leg = np.vstack([U1, B1])

Rz120 = np.array([[-0.5, -np.sqrt(3)/2, 0],
               [np.sqrt(3)/2, -0.5, 0],
               [0,0,1]])

W1 = null_space(J_leg.T)
adjoint_transformation = np.zeros((6,6))
adjoint_transformation[:3,:3] = Rz120
adjoint_transformation[3:,3:] = Rz120

W2 = adjoint_transformation @ W1
W3 = adjoint_transformation @ W2

J_c = np.hstack([W1, W2, W3])

U, S, Vt = np.linalg.svd(J_c)

pprint(S)
