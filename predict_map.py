# predict_map.py (temporal-context aware)
import xarray as xr
import numpy as np
import torch
import rasterio
from rasterio.transform import from_origin

print('Loading era5_sample.nc...')
ds = xr.open_dataset('era5_sample.nc')
print(ds)

# detect input var names same as in build_dataset
possible_vars = {
    'pwv': ['total_column_water_vapour','tcwv','tcw'],
    'ozone': ['total_column_ozone','tco3','o3'],
    't2m': ['t2m','2m_temperature','2m_temp'],
    'sp': ['surface_pressure','sp','spress']
}

def find_first(aliases, ds):
    for a in aliases:
        if a in ds.variables:
            return a
    return None

vars_in = []
for key, aliases in possible_vars.items():
    v = find_first(aliases, ds)
    if v is None:
        raise KeyError(f"Could not find variable for {key}. Tried: {aliases}")
    vars_in.append(v)

# detect time coordinate name
time_names = ['time','valid_time','validity_time','times']
time_coord = None
for tn in time_names:
    if tn in ds.coords:
        time_coord = tn
        break
if time_coord is None:
    # fallback to first dim with size>1
    for d, s in ds.dims.items():
        if s > 1:
            time_coord = d
            break
print("Using channels:", vars_in)
print("Using time coord:", time_coord)

# load normalization stats to infer context
mu = np.load('dataset/stat_mu.npy')
std = np.load('dataset/stat_std.npy')
feat_len = mu.shape[0]
n_vars = len(vars_in)
if feat_len % n_vars != 0:
    raise ValueError(f"Inferred features {feat_len} not divisible by number of variables {n_vars}")
context = feat_len // n_vars
print("Inferred context:", context, " (timesteps per variable)")

# choose time index to predict: use index = context-1 so we have context timesteps available (0..context-1)
t_idx = context - 1
if t_idx >= ds.dims[time_coord]:
    # fallback: use last index
    t_idx = ds.dims[time_coord] - 1
print("Using time index:", t_idx, " -> time =", str(ds.coords[time_coord].values[t_idx]))

# Build feature stacks in the same order as build_dataset:
# For each variable in vars_in:
#   for rel in range(context): append variable at time index rel (0..context-1)
feat_list = []
for v in vars_in:
    for rel in range(context):
        # compute index: for early times we use the earliest available times (i.e., rel)
        idx = rel
        # guard: if idx out of range, clip to 0 or last
        if idx < 0:
            idx = 0
        if idx >= ds.dims[time_coord]:
            idx = ds.dims[time_coord] - 1
        arr = ds[v].isel({time_coord: idx}).values  # (lat, lon)
        feat_list.append(arr)

# Stack into (features, lat, lon)
arr_stack = np.stack(feat_list, axis=0)
feat_count, lat, lon = arr_stack.shape
print("Feature stack shape (feat,lat,lon):", arr_stack.shape)

# Rearrange to (lat, lon, features) then flatten to (n_pixels, features)
arr_trans = arr_stack.transpose(1,2,0)  # (lat, lon, features)
Xpix = arr_trans.reshape(-1, feat_count)  # (n_pixels, feat_count)

# Normalize using saved stats
Xn = (Xpix - mu) / (std + 1e-6)

# Mask NaNs
nan_mask = np.any(np.isnan(Xn), axis=1)
Xn[nan_mask] = 0.0

# Load model
class MLP(torch.nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_ch, 64), torch.nn.ReLU(),
            torch.nn.Linear(64,32), torch.nn.ReLU(),
            torch.nn.Linear(32,1)
        )
    def forward(self,x): return self.net(x).squeeze(-1)

# load model weights (trained script saves to model/model_small.pth)
model_path = 'model/model_small.pth'
import os
if not os.path.exists(model_path):
    # fallback to older path
    if os.path.exists('model_small.pth'):
        model_path = 'model_small.pth'
    else:
        raise FileNotFoundError(f"Model file not found at model/model_small.pth or model_small.pth")

model = MLP(Xn.shape[1])
model.load_state_dict(torch.load(model_path, map_location='cpu'))
model.eval()

with torch.no_grad():
    preds = model(torch.tensor(Xn, dtype=torch.float32)).numpy()

preds[nan_mask] = np.nan
pred_map = preds.reshape(lat, lon)

# create geotransform (works for regular lat-lon grids)
lats = ds.coords[[c for c in ds.coords if c.lower().startswith('lat')][0]].values
lons = ds.coords[[c for c in ds.coords if c.lower().startswith('lon')][0]].values
resx = (lons.max() - lons.min()) / (lon-1)
resy = (lats.max() - lats.min()) / (lat-1)
transform = from_origin(lons.min()-resx/2, lats.max()+resy/2, resx, resy)

with rasterio.open('pred_cape.tif', 'w', driver='GTiff',
                   height=pred_map.shape[0], width=pred_map.shape[1],
                   count=1, dtype='float32', crs='EPSG:4326', transform=transform) as dst:
    dst.write(pred_map.astype('float32'), 1)

print("GeoTIFF saved: pred_cape.tif")
