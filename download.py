"""
Direct Raw Downloader for ChaLearn First Impressions V2
Bypasses dataset streaming; directly fetches raw archives to disk.
"""

import os
import tarfile
import zipfile
from huggingface_hub import snapshot_download
from utils import DEFAULT_BASE_DIR

BASE_DIR = os.path.join(DEFAULT_BASE_DIR, "dataset_raw")
EXTRACT_DIR = os.path.join(BASE_DIR, "extracted_videos")
os.makedirs(EXTRACT_DIR, exist_ok=True)

print("[*] Step 1: Downloading all raw files from Hugging Face repository...")
repo_path = snapshot_download(
    repo_id="yeray142/first-impressions-v2",
    repo_type="dataset",
    local_dir=os.path.join(BASE_DIR, "hf_repo"),
    local_dir_use_symlinks=False
)
print(f"[✓] Download complete. Raw repository saved to: {repo_path}")

print("\n[*] Step 2: Unpacking archive files...")
for root, _, files in os.walk(repo_path):
    for f in files:
        file_path = os.path.join(root, f)

        # Unpack .tar.gz archives
        if f.endswith((".tar.gz", ".tgz", ".tar")):
            print(f"[-] Extracting tar archive: {f}")
            with tarfile.open(file_path, "r:*") as tar:
                tar.extractall(EXTRACT_DIR)

        # Unpack .zip archives
        elif f.endswith(".zip"):
            print(f"[-] Extracting zip archive: {f}")
            with zipfile.ZipFile(file_path, "r") as zip_ref:
                zip_ref.extractall(EXTRACT_DIR)

print("\n" + "="*60)
print(f"[✓] All raw data downloaded and extracted!")
print(f"[✓] Check files at: {EXTRACT_DIR}")
print("="*60)
