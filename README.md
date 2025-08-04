## Download Sentinel-2 Tiles for Dataset 

This repository is dedicated on the download and creation of a dataset covering Iberian Peninsule for the year of 2023.
It uses the strategy of searching on STAC catalogue and querying it over an AOI, filtering by a max_cloud_cover

The config.yaml file holds all the dataset construction related and the notebook holds exploration of the dataset and sampling strategies to maximize diversity of the scene creation

The strategy follows on searching at STAC catalogue in order to retrieve the scenes and analyse: Cloud Cover, Spatial Distribution
The file to the mentioned handler above is: generate_ds.py 

Where, after the construction of the dataframes containing the URL link of the S3 Bucket and pre-analysis of the dataset, can be download it at: download_v1_egf.py

Acknowledgements:
 
 A considerable part of the code is created by Sebastien Tetauld with my own modifications of it.

 [Sebastien Tetauld]("https://github.com/sebastien-tetaud")
