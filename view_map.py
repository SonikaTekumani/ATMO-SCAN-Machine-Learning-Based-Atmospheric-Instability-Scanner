# view_map.py
import rasterio, matplotlib.pyplot as plt
import numpy as np

with rasterio.open('pred_cape.tif') as src:
    arr = src.read(1)
plt.figure(figsize=(8,6))
plt.imshow(arr, origin='upper')
plt.title('Predicted CAPE')
plt.colorbar(label='CAPE (J/kg)')
plt.tight_layout()
plt.show()

# Quick stats
print("shape:", arr.shape)
print("min,mean,max (ignoring NaN):", np.nanmin(arr), np.nanmean(arr), np.nanmax(arr))

