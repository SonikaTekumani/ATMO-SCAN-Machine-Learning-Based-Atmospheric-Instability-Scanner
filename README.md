Use the files in this repo to download a small ERA5 sample (requires Copernicus CDS account), build a compact dataset, train a small MLP regression to predict CAPE, and produce a GeoTIFF pred_cape.tif for a chosen time slice.

High-level steps

Create conda env and install dependencies.

Add CDS API credentials to ~/.cdsapirc (use .cdsapirc.example as a template).

Run download_era5_sample.py (edit area/dates/times if needed).

Run build_dataset.py to build dataset/X.npy and dataset/Y.npy.

Run train_small_model.py to train and save model_small.pth.

Run predict_map.py to create pred_cape.tif.

Open pred_cape.tif in QGIS or plot with matplotlib.