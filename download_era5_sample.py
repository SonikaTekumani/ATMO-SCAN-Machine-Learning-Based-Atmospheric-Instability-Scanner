import cdsapi


c = cdsapi.Client(
    url='https://cds.climate.copernicus.eu/api',
    key='1faebc0e-1429-435d-87dc-cf5c43a0c1ad'
)


# Example small box (change to your region)
area = [33, 68, 6, 98] # North, West, South, East


c.retrieve(
'reanalysis-era5-single-levels',
{
'product_type': 'reanalysis',
'variable': [
'total_column_water_vapour', 'total_column_ozone',
'2m_temperature', 'surface_pressure',
'convective_available_potential_energy'
],
'year': '2023',
'month': '06',
'day': ['01','02','03','04','05','06','07'],
'time': ['00:00','06:00','12:00','18:00'],
'area': area,
'format': 'netcdf',
},
'era5_sample.nc')


print("Requested ERA5 data. Check your CDS account for download progress.")