"""
@file 02_dtw_variants.py
@brief DTWC++ DTW Variants — Compare 5 of the 7 DTW distance measures.
@details Demonstrates: Standard DTW, DDTW, WDTW, ADTW, Soft-DTW.
@author Volkan Kumtepeli
@date 03 Apr 2026
"""

import numpy as np
import dtwcpp

# Create two time series
t = np.linspace(0, 4 * np.pi, 200)
x = np.sin(t)
y = np.sin(t + 0.5)  # phase-shifted version

print("=== DTW Variant Comparison ===")
print(f"Series length: {len(x)}")
print()

# Standard DTW
d_std = dtwcpp.distance.dtw(x, y, band=-1)
print(f"Standard DTW:     {d_std:.4f}")

# Banded DTW (Sakoe-Chiba)
d_banded = dtwcpp.distance.dtw(x, y, band=20)
print(f"Banded DTW (b=20): {d_banded:.4f}")

# DDTW — Derivative DTW (shape-based, ignores amplitude)
d_ddtw = dtwcpp.distance.dtw(x, y, variant="ddtw")
print(f"DDTW (derivative): {d_ddtw:.4f}")

# WDTW — Weighted DTW (weights a step by its distance from the diagonal): a larger g
# makes off-diagonal steps relatively costlier and lowers the absolute value of long series
d_wdtw_lo = dtwcpp.distance.dtw(x, y, variant="wdtw", wdtw_g=0.01)
d_wdtw_hi = dtwcpp.distance.dtw(x, y, variant="wdtw", wdtw_g=0.5)
print(f"WDTW (g=0.01):    {d_wdtw_lo:.4g}")
print(f"WDTW (g=0.50):    {d_wdtw_hi:.4g}")

# ADTW — Amerced DTW (penalizes non-diagonal steps)
d_adtw_lo = dtwcpp.distance.dtw(x, y, variant="adtw", adtw_penalty=0.1)
d_adtw_hi = dtwcpp.distance.dtw(x, y, variant="adtw", adtw_penalty=5.0)
print(f"ADTW (p=0.1):     {d_adtw_lo:.4f}  (lenient)")
print(f"ADTW (p=5.0):     {d_adtw_hi:.4f}  (strict)")

# Soft-DTW — Differentiable (for gradient-based optimization)
d_soft_lo = dtwcpp.distance.dtw(x, y, variant="softdtw", sdtw_gamma=0.01)
d_soft_hi = dtwcpp.distance.dtw(x, y, variant="softdtw", sdtw_gamma=10.0)
print(f"Soft-DTW (g=0.01): {d_soft_lo:.4f}  (~ hard DTW)")
print(f"Soft-DTW (g=10):  {d_soft_hi:.4f}  (smooth)")

# Soft-DTW gradient — unique to Soft-DTW, enables optimization
grad = dtwcpp.soft_dtw_gradient(x, y, gamma=1.0)
print(f"\nSoft-DTW gradient norm: {np.linalg.norm(grad):.4f}")
print(f"Gradient shape: {len(grad)} (same as input series)")

# --- Preprocessing: derivative transform ---
dx = dtwcpp.derivative_transform(x)
print(f"\nDerivative transform: first 5 values = {[f'{v:.3f}' for v in dx[:5]]}")

# --- Z-normalization ---
z = dtwcpp.z_normalize([10, 20, 30, 40, 50])
print(f"Z-normalize([10..50]) = [{', '.join(f'{v:.3f}' for v in z)}]")
print(f"  Mean = {np.mean(z):.6f}, Std = {np.std(z):.6f}")

