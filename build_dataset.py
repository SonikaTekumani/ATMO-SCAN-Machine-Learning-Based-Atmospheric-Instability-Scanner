# build_dataset.py (final clean version with temporal context)
import xarray as xr
import numpy as np
import os

print('Loading era5_sample.nc...')
ds = xr.open_dataset('era5_sample.nc')
print(ds)

# --- Auto-detect variable names ---
var_aliases = {
    'tcwv': ['total_column_water_vapour','tcwv','tcw'],
    'tco3': ['total_column_ozone','tco3','o3'],
    't2m': ['t2m','2m_temperature','2m_temp'],
    'sp': ['surface_pressure','sp'],
}
label_aliases = ['cape','convective_available_potential_energy']

def find_var(dataset, aliases):
    for a in aliases:
        if a in dataset.variables:
            return a
    return None

vars_in = []
for key, aliases in var_aliases.items():
    found = find_var(ds, aliases)
    if found is None:
        raise KeyError(f"Could not find variable for {key}, tried {aliases}")
    vars_in.append(found)

label = find_var(ds, label_aliases)
if label is None:
    raise KeyError(f"Could not find label variable, tried {label_aliases}")

print("Using input variables:", vars_in)
print("Using label variable:", label)

# --- find time coordinate ---
time_candidates = ['time','valid_time','validity_time']
time_coord = None
for t in time_candidates:
    if t in ds.coords:
        time_coord = t
        break
if time_coord is None:
    raise KeyError("Could not detect time coordinate")

print("Using time coordinate:", time_coord)

# --- Load raw arrays (time, lat, lon) ---
inputs = np.stack([ds[v].values for v in vars_in], axis=1)  # (time, channels, lat, lon)
y = ds[label].values                                       # (time, lat, lon)

time, channels, lat, lon = inputs.shape

# --- TEMPORAL CONTEXT ---
context = 3  # number of time steps: (t-2, t-1, t)
samples = []
labels = []

for t in range(context-1, time):
    Xt = inputs[t-context+1:t+1]        # shape (context, channels, lat, lon)
    Xt = Xt.transpose(1,2,3,0)          # (channels, lat, lon, context)
    Xt = Xt.reshape(channels*context, lat, lon)  # stack context
    Xt = Xt.transpose(1,2,0)            # → (lat, lon, features)
    
    samples.append(Xt.reshape(-1, channels*context))
    labels.append(y[t].reshape(-1))

Xbig = np.concatenate(samples, axis=0)
Ybig = np.concatenate(labels, axis=0)

# --- Remove NaNs ---
mask = ~np.isnan(Ybig)
Xbig = Xbig[mask]
Ybig = Ybig[mask]

# --- Normalize ---
mu = Xbig.mean(axis=0)
std = Xbig.std(axis=0)
Xn = (Xbig - mu) / (std + 1e-6)

# --- Save ---
os.makedirs('dataset', exist_ok=True)
np.save('dataset/X.npy', Xn.astype(np.float32))
np.save('dataset/Y.npy', Ybig.astype(np.float32))
np.save('dataset/stat_mu.npy', mu)
np.save('dataset/stat_std.npy', std)

print("Dataset built successfully.")
print("X shape:", Xn.shape)
print("Y shape:", Ybig.shape)
