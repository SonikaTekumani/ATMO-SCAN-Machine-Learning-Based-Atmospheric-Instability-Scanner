# view_and_validate.py
import xarray as xr, rasterio, numpy as np, matplotlib.pyplot as plt

ds = xr.open_dataset('era5_sample.nc')
# use the same time index used by predict_map.py (context-1 -> index 2)
true = ds['cape'].isel(valid_time=2).values

with rasterio.open('pred_cape.tif') as src:
    pred = src.read(1)

mask = ~np.isnan(pred)
diff = pred - true
rmse = (np.nanmean((diff[mask])**2))**0.5
corr = np.corrcoef(pred[mask].ravel(), true[mask].ravel())[0,1]
print(f"RMSE: {rmse:.3f}  Pearson corr: {corr:.3f}")

plt.figure(figsize=(15,5))
plt.subplot(1,3,1); plt.imshow(true, origin='upper'); plt.title('ERA5 CAPE (truth)'); plt.colorbar()
plt.subplot(1,3,2); plt.imshow(pred, origin='upper'); plt.title('Predicted CAPE'); plt.colorbar()
plt.subplot(1,3,3); plt.imshow(diff, origin='upper', cmap='bwr', vmin=-np.nanpercentile(abs(diff),99), vmax=np.nanpercentile(abs(diff),99)); plt.title('Diff (pred - truth)'); plt.colorbar()
plt.tight_layout()
plt.show()
