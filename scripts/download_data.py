import os
import urllib.request
import zipfile
import shutil
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

def download_file(url, filepath):
    """Downloads a file from a URL to a local filepath."""
    req = urllib.request.Request(
        url,
        headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    )
    with urllib.request.urlopen(req) as response, open(filepath, 'wb') as out_file:
        shutil.copyfileobj(response, out_file)

def download_single_file(url, filepath, progress_list):
    """Downloads a single file and tracks progress."""
    download_file(url, filepath)
    progress_list.append(filepath)
    print(f"\rDownloaded {len(progress_list)} files...", end="", flush=True)

def download_from_hf_mirror(raw_dir):
    """Downloads SMAP/MSL dataset from the Hugging Face mirror in parallel."""
    print("S3 download failed/forbidden. Falling back to Hugging Face mirror...")
    
    # Query HF API for file list
    api_url = "https://huggingface.co/api/datasets/appleparan/telemanom"
    req = urllib.request.Request(api_url, headers={'User-Agent': 'Mozilla/5.0'})
    
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
            siblings = data.get('siblings', [])
    except Exception as e:
        print(f"Error querying Hugging Face API: {e}")
        raise
        
    # Filter files that belong to train/test raw dataset
    train_files = [s['rfilename'] for s in siblings if s['rfilename'].startswith('data/data/train/')]
    test_files = [s['rfilename'] for s in siblings if s['rfilename'].startswith('data/data/test/')]
    
    total_files = len(train_files) + len(test_files)
    if total_files == 0:
        raise ValueError("No files found in Hugging Face mirror.")
        
    print(f"Found {len(train_files)} train files and {len(test_files)} test files on mirror.")
    
    dest_train = os.path.join(raw_dir, "train")
    dest_test = os.path.join(raw_dir, "test")
    os.makedirs(dest_train, exist_ok=True)
    os.makedirs(dest_test, exist_ok=True)
    
    # Prepare download tasks
    tasks = []
    hf_base_url = "https://huggingface.co/datasets/appleparan/telemanom/resolve/main/"
    
    for rfilename in train_files:
        url = hf_base_url + rfilename
        basename = os.path.basename(rfilename)
        dest_path = os.path.join(dest_train, basename)
        tasks.append((url, dest_path))
        
    for rfilename in test_files:
        url = hf_base_url + rfilename
        basename = os.path.basename(rfilename)
        dest_path = os.path.join(dest_test, basename)
        tasks.append((url, dest_path))
        
    # Download in parallel using ThreadPoolExecutor
    print(f"Downloading {total_files} files in parallel...")
    progress_list = []
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(download_single_file, url, path, progress_list): (url, path) for url, path in tasks}
        for future in as_completed(futures):
            url, path = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"\nFailed to download {url}: {e}")
                raise
                
    print("\nMirror download complete.")

def main():
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")
    zip_path = os.path.join(raw_dir, "data.zip")
    csv_path = os.path.join(raw_dir, "labeled_anomalies.csv")
    
    # URL configurations
    data_url = "https://s3-us-west-2.amazonaws.com/telemanom/data.zip"
    csv_url = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
    
    # 1. Create data/raw/ if it doesn't exist
    os.makedirs(raw_dir, exist_ok=True)
    
    # 2. Download the ground truth metadata labels
    try:
        download_file(csv_url, csv_path)
        print("Downloaded ground truth labels.")
    except Exception as e:
        print(f"Error downloading labeled_anomalies.csv: {e}")
        raise
        
    # 3. Attempt to download the data zip from S3, fallback to HF mirror if fail
    s3_success = False
    try:
        print(f"Attempting to download S3 data zip from {data_url}...")
        download_file(data_url, zip_path)
        print("S3 download complete.")
        s3_success = True
    except Exception as e:
        print(f"S3 download failed (e.g. 403 Forbidden): {e}")
        
    if s3_success:
        # Extract data.zip
        print("Extracting data.zip...")
        temp_extract_dir = os.path.join(raw_dir, "temp_extracted")
        os.makedirs(temp_extract_dir, exist_ok=True)
        
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(temp_extract_dir)
                
            # Find train and test directories inside temp_extract_dir recursively
            train_src = None
            test_src = None
            for root, dirs, files in os.walk(temp_extract_dir):
                if "train" in dirs:
                    train_src = os.path.join(root, "train")
                if "test" in dirs:
                    test_src = os.path.join(root, "test")
                    
            # Setup final destination paths
            dest_train = os.path.join(raw_dir, "train")
            dest_test = os.path.join(raw_dir, "test")
            
            # Clean up existing folders
            if os.path.exists(dest_train):
                shutil.rmtree(dest_train)
            if os.path.exists(dest_test):
                shutil.rmtree(dest_test)
                
            # Move extracted directories to data/raw/
            if train_src:
                shutil.move(train_src, dest_train)
            if test_src:
                shutil.move(test_src, dest_test)
                
            print("Extraction and organization complete.")
        except Exception as e:
            print(f"Error during S3 zip extraction: {e}")
            raise
        finally:
            if os.path.exists(temp_extract_dir):
                shutil.rmtree(temp_extract_dir)
                
        # Clean up data.zip after extraction
        if os.path.exists(zip_path):
            os.remove(zip_path)
            print("Cleaned up data.zip.")
    else:
        # Download from HF mirror fallback
        try:
            download_from_hf_mirror(raw_dir)
        except Exception as e:
            print(f"Hugging Face mirror download failed: {e}")
            raise
            
    # Print success summary showing file counts in train and test directories
    dest_train = os.path.join(raw_dir, "train")
    dest_test = os.path.join(raw_dir, "test")
    train_count = len([f for f in os.listdir(dest_train) if f.endswith('.npy')]) if os.path.exists(dest_train) else 0
    test_count = len([f for f in os.listdir(dest_test) if f.endswith('.npy')]) if os.path.exists(dest_test) else 0
    csv_exists = os.path.exists(csv_path)
    
    print("\n" + "="*40)
    print("DOWNLOAD AND EXTRACTION SUCCESS SUMMARY")
    print("="*40)
    print(f"Destination folder: {raw_dir}")
    print(f"Train (.npy) files count: {train_count}")
    print(f"Test (.npy) files count: {test_count}")
    print(f"labeled_anomalies.csv downloaded: {csv_exists}")
    print("="*40)

if __name__ == "__main__":
    main()
