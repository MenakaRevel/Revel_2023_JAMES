#!/opt/local/bin/python
# -*- coding: utf-8 -*-
# import numpy as np
import datetime
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

area_thr=10000.0


# Read space-delimited files (escaped + properly)
df_dis = pd.read_csv("/cluster/data8/menaka/CaMa_map/map/conus_06min/USGS_alloc.txt", delim_whitespace=True)
df_lev = pd.read_csv("/cluster/data8/menaka/CaMa_map/map/conus_06min/USGS_levelgauge.txt", delim_whitespace=True)

print (df_dis.head())

print (df_lev.head())


# Filter discharge file
df_dis = df_dis[(df_dis['area_Input'] > area_thr) & (df_dis['Type'] >= 0)]

# Filter level file (note fixed parentheses and logic)
df_lev = df_lev[(df_lev['area'] > area_thr) & (df_lev['Type'] > 0) & (df_lev['Type'] != 3)]

# Find common IDs
common_ids = set(df_dis['ID']).intersection(df_lev['ID'])

# Optionally, create a dataframe with those IDs
df_common = df_dis[df_dis['ID'].isin(common_ids)]

# Print or save
print(f"Number of common IDs: {len(common_ids)}")
print(df_common[['ID']])


# need save files
df_dis[df_dis['ID'].isin(common_ids)].to_csv("../dat/USGS_streamflow_gagues.csv", index=False)
df_lev[df_lev['ID'].isin(common_ids)].to_csv("../dat/USGS_streamlevel_gagues.csv", index=False)

'''
# ==== Plot using Cartopy ====
plt.figure(figsize=(10, 8))
ax = plt.axes(projection=ccrs.PlateCarree())

# Add map features
ax.add_feature(cfeature.LAND, facecolor="lightgray")
ax.add_feature(cfeature.OCEAN, facecolor="aliceblue")
ax.add_feature(cfeature.BORDERS, edgecolor="black", linewidth=0.5)
ax.add_feature(cfeature.COASTLINE, edgecolor="black", linewidth=0.5)
ax.add_feature(cfeature.LAKES, facecolor="lightblue", edgecolor="black", linewidth=0.3)
ax.add_feature(cfeature.RIVERS, edgecolor="blue", linewidth=0.3)
ax.add_feature(cfeature.STATES, edgecolor="gray", linewidth=0.3)

# Plot points
plt.scatter(df_common['lon'], df_common['lat'],
            color='red', s=15, transform=ccrs.PlateCarree(),
            label=f'Common USGS IDs (N={len(common_ids)})')

# Set view limits (CONUS)
ax.set_extent([-130, -65, 24, 52], crs=ccrs.PlateCarree())

# Titles and labels
plt.title(f"Common USGS Stations (area > {area_thr})")
plt.legend(loc='lower left')
plt.savefig("../figures/filtered_USGS_gagues.jpg", dpi=300)
'''
# # Level Columns and desired order
# cols_lev = [
#     'ID', 'lat', 'lon', 'area_Input', 'Type', 'ix1', 'iy1', 'ix2', 'iy2',
#     'elv_outlet', 'elv_gauge', 'elv_upst', 'dst_outlet', 'dst_upst', 'upa_outlet'
# ]

# # Ensure all columns exist (fill with -999 if missing)
# for col in cols_lev:
#     if col not in df_lev.columns:
#         df_lev[col] = -999.0

# # Cast integer columns properly
# int_cols = ['ID', 'Type', 'ix1', 'iy1', 'ix2', 'iy2']
# for col in int_cols:
#     df_lev[col] = df_lev[col].astype(int)

# # Level Column formats (adjust width for alignment)
# col_formats_lev = {
#     'ID': '{:>10d}',
#     'lat': '{:>8.3f}',
#     'lon': '{:>8.3f}',
#     'area_Input': '{:>10.1f}',
#     'Type': '{:>6d}',
#     'ix1': '{:>6d}',
#     'iy1': '{:>6d}',
#     'ix2': '{:>6d}',
#     'iy2': '{:>6d}',
#     'elv_outlet': '{:>10.2f}',
#     'elv_gauge': '{:>10.2f}',
#     'elv_upst': '{:>10.2f}',
#     'dst_outlet': '{:>10.2f}',
#     'dst_upst': '{:>10.2f}',
#     'upa_outlet': '{:>10.2f}'
# }

# # Function to write fixed-width txt
# def save_lev_txt(df, filename):
#     with open(filename, 'w') as f:
#         # Header with spaces
#         header = '  '.join([f"{col:>10}" for col in cols_lev])
#         f.write(header + '\n')
        
#         # Rows
#         for _, row in df.iterrows():
#             line = ''.join([col_formats_lev[col].format(row[col]) for col in cols_lev])
#             f.write(line + '\n')

# # Filter for common IDs
# df_lev_common = df_lev[df_lev['ID'].isin(common_ids)]
# print (df_lev_common)
# print (df_lev[df_lev['ID'].isin(common_ids)])


# # Save files
# save_lev_txt(df_lev_common, "../dat/USGS_streamlevel_gagues.txt")

# # Columns and order for discharge files
# cols_dis = [
#     'ID', 'lat', 'lon', 'area_Input', 'area_CaMa', 'error', 'diff',
#     'Type', 'ix1', 'iy1', 'ix2', 'iy2', 'area1', 'area2'
# ]

# # Ensure all columns exist (fill with -999 if missing)
# for col in cols_dis:
#     if col not in df_dis.columns:
#         df_dis[col] = -999.0

# # Cast integer columns
# int_cols_dis = ['ID', 'Type', 'ix1', 'iy1', 'ix2', 'iy2']
# for col in int_cols_dis:
#     df_dis[col] = df_dis[col].astype(int)

# # Column formats (adjust width for alignment)
# col_formats_dis = {
#     'ID': '{:>10d}',
#     'lat': '{:>8.3f}',
#     'lon': '{:>8.3f}',
#     'area_Input': '{:>10.2f}',
#     'area_CaMa': '{:>10.2f}',
#     'error': '{:>10.2f}',
#     'diff': '{:>10.2f}',
#     'Type': '{:>6d}',
#     'ix1': '{:>6d}',
#     'iy1': '{:>6d}',
#     'ix2': '{:>6d}',
#     'iy2': '{:>6d}',
#     'area1': '{:>10.1f}',
#     'area2': '{:>10.1f}'
# }

# # Function to write fixed-width discharge txt
# def save_dis_txt(df, filename):
#     with open(filename, 'w') as f:
#         # Write header
#         header = ''.join([f"{col:>10}" for col in cols_dis])
#         f.write(header + '\n')
        
#         # Write each row
#         for _, row in df.iterrows():
#             line = ''.join([col_formats_dis[col].format(row[col]) for col in cols_dis])
#             f.write(line + '\n')

# # Filter for common IDs
# df_dis_common = df_dis[df_dis['ID'].isin(common_ids)]

# # Save
# save_dis_txt(df_dis_common, "../dat/USGS_streamflow_gagues.txt")


# # # need save files
# # df_dis[df_dis['ID'].isin(common_ids)].to_csv("../dat/USGS_streamflow_gagues.csv", sep='\t', index=False)
# # df_lev[df_lev['ID'].isin(common_ids)].to_csv("../dat/USGS_streamlevel_gagues.csv", sep='\t', index=False)