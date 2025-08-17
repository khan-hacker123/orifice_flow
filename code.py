import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

D_pipe = 0.034
A_pipe = np.pi * (D_pipe/2)**2

d12, d19, d25 = 0.012, 0.019, 0.025
A12 = np.pi*(d12/2)**2
A19 = np.pi*(d19/2)**2
A25 = np.pi*(d25/2)**2

MBAR_TO_PA = 100.0   # 1 mbar = 100 Pa

T_C = 26.0; T_K = T_C + 273.15
P_mmHg = 749.0; P_Pa = P_mmHg * 133.322
R_air = 287.058
rho = P_Pa / (R_air * T_K)

print(f"rho = {rho:.3f} kg/m³")

data12 = np.array([
    [6.7,35],[7.9,50],[9,67],[10,84],[11.1,105],
    [12,125],[13,150],[14,179],[15,208],[16,244]
])
data19 = np.array([
    [9.99,13],[12.7,22],[16,36],[19,51],[20.2,58],
    [22.41,73],[26.81,107],[28.8,125],[32,159],[39.22,257]
])
data25 = np.array([
    [21.9,16],[26,23],[28.8,28],[32.5,36],[35.9,44],
    [39.1,52],[42.1,60],[45.6,72],[49.9,87],[55.4,109]
])

# Step 1: Qdot = A_pipe * V
V12, dP12_mbar = data12[:,0], data12[:,1]
V19, dP19_mbar = data19[:,0], data19[:,1]
V25, dP25_mbar = data25[:,0], data25[:,1]

Q12 = A_pipe * V12
Q19 = A_pipe * V19
Q25 = A_pipe * V25

# Step 2: alpha*epsilon
dP12 = dP12_mbar * MBAR_TO_PA
dP19 = dP19_mbar * MBAR_TO_PA
dP25 = dP25_mbar * MBAR_TO_PA

alpha_eps12 = Q12 / (A12 * np.sqrt(2*dP12/rho))
alpha_eps19 = Q19 / (A19 * np.sqrt(2*dP19/rho))
alpha_eps25 = Q25 / (A25 * np.sqrt(2*dP25/rho))

# Step 3: Make DataFrames
df12 = pd.DataFrame({"Qdot_12": Q12, "alpha_eps_12": alpha_eps12})
df19 = pd.DataFrame({"Qdot_19": Q19, "alpha_eps_19": alpha_eps19})
df25 = pd.DataFrame({"Qdot_25": Q25, "alpha_eps_25": alpha_eps25})
df = pd.concat([df12, df19, df25], axis=1)

print("\nComputed table (first rows):")
print(df.round(5))

from sklearn.linear_model import LinearRegression

# Step 4: Plot (with individual best fits for each diameter)
plt.figure(figsize=(12,4))
plt.plot(Q12, alpha_eps12, 'o-', label="12 mm data")
plt.plot(Q19, alpha_eps19, 's-', label="19 mm data")
plt.plot(Q25, alpha_eps25, '^-', label="25 mm data")

# ===== Best Fit Lines for Each Diameter =====
# 12 mm
m12, c12 = np.polyfit(Q12, alpha_eps12, 1)
plt.plot(Q12, m12*Q12 + c12, 'b--', label=f"12 mm fit: y={m12:.3f}x+{c12:.3f}")

# 19 mm
m19, c19 = np.polyfit(Q19, alpha_eps19, 1)
plt.plot(Q19, m19*Q19 + c19, 'g--', label=f"19 mm fit: y={m19:.3f}x+{c19:.3f}")

# 25 mm
m25, c25 = np.polyfit(Q25, alpha_eps25, 1)
plt.plot(Q25, m25*Q25 + c25, 'r--', label=f"25 mm fit: y={m25:.3f}x+{c25:.3f}")

plt.xlabel("Qdot (m³/s)")
plt.ylabel("alpha*epsilon")
plt.title("Individual Best Fits per Orifice Diameter")
plt.grid()
plt.legend()

# Scaling
plt.xlim(0, 0.08)
plt.ylim(0.55, 0.78)

plt.tight_layout()
plt.show()

print(f"12 mm fit: y = {m12:.4f}x + {c12:.4f}")
print(f"19 mm fit: y = {m19:.4f}x + {c19:.4f}")
print(f"25 mm fit: y = {m25:.4f}x + {c25:.4f}")
