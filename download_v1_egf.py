# src/download_sentinel_data.py

import os
import yaml
import pandas as pd
from loguru import logger
from datetime import datetime
from dotenv import load_dotenv
import time
import cv2 

# Import modules
from source.authorize.auth import S3Connector
from source.utils.utils import extract_s3_path_from_url
from source.utils.cdse_utils import parse_safe_manifest, filter_band_files, get_product

def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def setup_environment(config):
    """Set up environment variables and directories for the dataset"""
    # Keep these from environment variables
    ACCESS_KEY_ID = os.environ.get("ACCESS_KEY_ID")
    SECRET_ACCESS_KEY = os.environ.get("SECRET_ACCESS_KEY")

    # Get other parameters from config
    ENDPOINT_URL = config['endpoint_url']
    BUCKET_NAME = config['bucket_name']
    DATASET_VERSION = config['dataset_version']
    BASE_DIR = config['base_dir']
    DATASET_DIR = f"{BASE_DIR}/{DATASET_VERSION}"
    BANDS = config['bands']

    # Create directories
    # input_dir = os.path.join(DATASET_DIR, "input")
    # output_dir = os.path.join(DATASET_DIR, "output")
    # os.makedirs(input_dir, exist_ok=True)
    # os.makedirs(output_dir, exist_ok=True)

    # Setup connector
    connector = S3Connector(
        endpoint_url=ENDPOINT_URL,
        access_key_id=ACCESS_KEY_ID,
        secret_access_key=SECRET_ACCESS_KEY,
        region_name='default')

    s3 = connector.get_s3_resource()
    s3_client = connector.get_s3_client()

    return {
        'BUCKET_NAME': BUCKET_NAME,
        'DATASET_DIR': DATASET_DIR,
        'BANDS': BANDS,
        's3_client': s3_client
    }

def setup_logger(log_path, filename_prefix):
    """Setup logger with specified path and prefix"""
    log_filename = f"{log_path}/{filename_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logger.remove()
    logger.add(log_filename, format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")
    logger.add(lambda msg: print(msg, end=""), colorize=True, format="{message}")
    return log_filename

def download_sentinel_data(s3_client, bucket_name, df_train, df_val, bands, input_dir, output_dir, download_config):
    """Download the Sentinel data bands"""
    resize = download_config.get('resize', False)
    resize_target = download_config.get('resize_target', 1830)
    l1c_resolution = download_config.get('l1c_resolution', None)
    l2a_resolution = download_config.get('l2a_resolution', 60)
    max_attempts = download_config.get('max_attempts', 10)
    retry_delay = download_config.get('retry_delay', 10)

    # Download L1C data
    logger.info(f"Downloading {len(df_train)} L1C samples...")
    download_bands(
        s3_client=s3_client,
        bucket_name=bucket_name,
        df=df_train,
        product_type="L1C",
        bands=bands,
        resize=resize,
        resize_target=resize_target,
        resolution=l1c_resolution,
        output_dir=input_dir,
        max_attempts=max_attempts,
        retry_delay=retry_delay
    )

    # Download L2A data
    logger.info(f"Downloading {len(df_val)} L2A samples...")
    download_bands(
        s3_client=s3_client,
        bucket_name=bucket_name,
        df=df_val,
        product_type="L2A",
        bands=bands,
        resize=resize,
        resize_target=resize_target,
        resolution=l2a_resolution,
        output_dir=output_dir,
        max_attempts=max_attempts,
        retry_delay=retry_delay
    )

def download_bands(s3_client, bucket_name, df, bands, product_type, resolution, resize, resize_target, output_dir, max_attempts=10, retry_delay=10):
    """
    Download Sentinel-2 band files from S3 based on dataframe information.

    Args:
        s3_client: S3 client object
        bucket: S3 bucket object
        bucket_name: Name of the S3 bucket
        df (pd.DataFrame): DataFrame with 'S3Path' column containing S3 paths
        bands (list): List of bands to download
        product_type (str): Product type ('L1C' or 'L2A')
        resolution (int, optional): Resolution in meters. Required for L2A products.
        output_dir (str): Base directory to save files
        max_attempts (int): Maximum number of download attempts
        retry_delay (int): Delay between retry attempts in seconds
    """

    for index, row in df.iterrows():
        # Extract base S3 URL
        s3_base_url = extract_s3_path_from_url(row['S3Path']).replace("/eodata","")
        s3_manifest_url = f"{s3_base_url}/manifest.safe"
        _, filename = os.path.split(s3_manifest_url)

        # Try to download manifest file with retry logic
        attempt = 0
        content = None

        while attempt < max_attempts:
            try:
                # Get the manifest file
                response = s3_client.get_object(Bucket=bucket_name, Key=s3_manifest_url)
                # Check if successful
                if response["ResponseMetadata"]['HTTPStatusCode'] == 200:
                    content = response['Body'].read()
                    logger.info(f"Downloaded manifest from {s3_manifest_url}")
                    break
                else:
                    logger.warning(f"Unexpected status: {response['ResponseMetadata']['HTTPStatusCode']}")
                    attempt += 1
                    time.sleep(retry_delay)

            except Exception as e:
                logger.warning(f"Error downloading manifest: {str(e)}")
                attempt += 1
                time.sleep(retry_delay)

        if content is None:
            logger.error(f"Failed to download manifest after {max_attempts} attempts, skipping this product")
            continue

        df_tmp = parse_safe_manifest(content=content)
        df_bands = filter_band_files(df_tmp, bands=bands, product_type=product_type, resolution=resolution)

        for gr in df_bands['href']:
            # Create full S3 URL for the band file
            band_s3_url = f"{s3_base_url}/{gr}"

            # Extract just the filename from the path
            filename = os.path.basename(gr)

            # Extract product ID for folder structure
            path_safe = s3_base_url.split(os.sep)[7].replace(".SAFE","")
            path_save = os.path.join(output_dir, path_safe)
            os.makedirs(path_save, exist_ok=True)

            # Download the file with retry logic
            attempt = 0

            while attempt < max_attempts:
                try:
                    # Download the band file
                    # bucket.download_file(band_s3_url, f"{path_save}/{filename}")

                    output_path = f"{path_save}/{os.path.splitext(filename)[0]}.png"
                    get_product(s3_client=s3_client, bucket_name=bucket_name,
                                object_url=band_s3_url, output_path=output_path,
                           resize=resize, target_size=resize_target, interpolation=cv2.INTER_CUBIC,
                           format='PNG')
                    logger.info(f"Downloaded {filename} to {path_save}")
                    break
                except Exception as e:
                    logger.warning(f"Error downloading band file {filename}: {str(e)}")
                    attempt += 1
                    if attempt < max_attempts:
                        logger.info(f"Retrying download of {filename}, attempt {attempt+1} of {max_attempts}")
                        time.sleep(retry_delay)
                    else:
                        logger.error(f"Failed to download {filename} after {max_attempts} attempts")


def main():
    # Load environment variables
    load_dotenv()

    ## Retrieve csv
    ACCESS_KEY_ID = os.environ.get("ACCESS_KEY_ID")
    SECRET_ACCESS_KEY = os.environ.get("SECRET_ACCESS_KEY")
    version = "2024"
    DATASET_DIR = f"/mnt/disk/dataset/sentinel-ai-processor/{version}/"
    TRAIN_DIR = os.path.join(DATASET_DIR, "train")
    input_dir = os.path.join(TRAIN_DIR, "input")
    output_dir = os.path.join(TRAIN_DIR, "target")
    #TEST_DIR = f"{DATASET_DIR}/test/"
    #test_l1c_csv = os.path.join(TEST_DIR, "test_l1c.csv")
    #test_l2a_csv = os.path.join(TEST_DIR, "test_l2a.csv")
    train_l1c_csv = os.path.join(DATASET_DIR, "train_l1c.csv")
    train_l2a_csv = os.path.join(DATASET_DIR, "train_l2a.csv")
    CONFIG_path = os.path.join(DATASET_DIR, "config_dataset_20250723_143742.yaml")
    ENDPOINT_URL = 'https://eodata.dataspace.copernicus.eu'
    ENDPOINT_STAC = "https://stac.dataspace.copernicus.eu/v1/"
    BUCKET_NAME = "eodata"
    BANDS = ['B02', 'B03', 'B04', 'B08']

    config = load_config(CONFIG_path)

    # Log info
    logger.add("download_train_data.log", format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}", level="INFO")
    logger.info(f"Using configuration from: {CONFIG_path}")
    logger.info(f"Loading L1C train data from: {train_l1c_csv}")
    #logger.info(f"Loading L1C test data from: {test_l1c_csv}")
    logger.info(f"Loading L2A val data from: {train_l2a_csv}")
    #logger.info(f"Loading L2A test from: {test_l2a_csv}")

    # Load CSV files - TRAIN
    try:
        df_l1c_train = pd.read_csv(train_l1c_csv)
        logger.info(f"Loaded {len(df_l1c_train)} L1C train records")
        df_l2a_val = pd.read_csv(train_l2a_csv)
        logger.info(f"Loaded {len(df_l2a_val)} L2A val records")
        #df_l1c_test = pd.read_csv(test_l1c_csv)
        #logger.info(f"Loaded {len(df_l1c_test)} L1C test records")
        #df_l2a_test = pd.read_csv(test_l2a_csv)
        #logger.info(f"Loaded {len(df_l2a_test)} L2A test records")

        connector = S3Connector(
        endpoint_url=ENDPOINT_URL,
        access_key_id=ACCESS_KEY_ID,
        secret_access_key=SECRET_ACCESS_KEY,
        region_name='default')

        s3 = connector.get_s3_resource()
        s3_client = connector.get_s3_client()

        # Download data
        download_sentinel_data(
            s3_client=s3_client,
            bucket_name=BUCKET_NAME,
            df_train=df_l1c_train,
            df_val=df_l2a_val,
            bands=BANDS,
            input_dir=input_dir,
            output_dir=output_dir,
            download_config=config['download']
        )

        logger.info("Download completed successfully")

    except Exception as e:
        logger.error(f"Error during download process: {str(e)}")
        raise

if __name__ == "__main__":
    main()
