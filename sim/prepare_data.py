#!/usr/bin/env python3
"""
Prepare training data for ACT pick policy.

Uses av for fast bulk video decoding + LeRobotDataset API for correct format.

Steps:
1. Download Shrek0/so101-pick-default-50eps (30fps)
2. Downsample to 10fps, rename cameras (cam_top → front, cam_wrist → wrist)
3. Push resampled dataset to HuggingFace
4. Merge with Shrek0/pick_10 and Shrek0/pick_10_pt2 (already 10fps)
5. Push merged dataset

Usage:
    python prepare_data.py
    python prepare_data.py --skip-downsample
"""

import argparse
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HF_USER = "Oiki123"
RESAMPLED_REPO = f"{HF_USER}/so101_pick_50eps_10fps"
MERGED_REPO = f"{HF_USER}/so101_pick_merged"

SOURCE_30FPS = "Shrek0/so101-pick-default-50eps"
DATASET_10FPS_1 = "Shrek0/pick_10"
DATASET_10FPS_2 = "Shrek0/pick_10_pt2"

CAM_RENAME = {
    "observation.images.cam_top": "observation.images.front",
    "observation.images.cam_wrist": "observation.images.wrist",
}

FACTOR = 3  # 30fps / 10fps


def decode_video_frames(video_path, subsample=1):
    """Decode all frames from a video file using av. Returns list of HWC uint8 numpy arrays."""
    frames = []
    container = av.open(str(video_path))
    for i, frame in enumerate(container.decode(video=0)):
        if i % subsample == 0:
            frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    return frames


def downsample_and_rename():
    """Downsample 50eps from 30fps → 10fps and rename cameras."""
    print("=" * 60)
    print("Step 1: Downsample 30fps → 10fps + rename cameras")
    print("=" * 60)

    # Download raw dataset files
    print(f"\n  Downloading {SOURCE_30FPS}...")
    src_dir = Path(snapshot_download(
        repo_id=SOURCE_30FPS,
        repo_type="dataset",
        local_dir="/root/data_prep/source",
    ))
    print(f"  Downloaded to: {src_dir}")

    # Load source dataset to get features/metadata
    print("  Loading source dataset metadata...")
    source = LeRobotDataset(SOURCE_30FPS)
    print(f"  Source: {source.num_episodes} episodes, {len(source)} frames @ {source.fps}fps")

    # Build target features (renamed cameras, exclude auto-generated)
    META_KEYS = {"index", "episode_index", "frame_index", "timestamp", "task_index", "task"}
    features = {}
    for key, feat in source.features.items():
        if key in META_KEYS:
            continue
        new_key = CAM_RENAME.get(key, key)
        features[new_key] = feat
    print(f"  Target features: {list(features.keys())}")

    # Create target dataset via LeRobot API (ensures correct v3 format)
    print(f"  Creating {RESAMPLED_REPO} at 10fps...")
    target = LeRobotDataset.create(
        repo_id=RESAMPLED_REPO,
        fps=10,
        features=features,
        robot_type="so_follower",
        use_videos=True,
        image_writer_threads=4,
    )

    # Read ALL parquet data at once
    print("  Loading parquet data...")
    parquet_files = sorted((src_dir / "data").rglob("*.parquet"))
    df_all = pd.concat([pd.read_parquet(pf) for pf in parquet_files], ignore_index=True)
    print(f"  Loaded {len(df_all)} rows")

    # Find video files per camera per episode
    vid_dir = src_dir / "videos"
    cam_dirs = {
        "observation.images.cam_top": sorted((vid_dir / "observation.images.cam_top").rglob("*.mp4")),
        "observation.images.cam_wrist": sorted((vid_dir / "observation.images.cam_wrist").rglob("*.mp4")),
    }

    # Build episode→video file mapping
    # Videos are named like episode_000000.mp4 or file-000.mp4
    # Need to figure out which video corresponds to which episode
    print("  Building episode-to-video mapping...")

    # Get episode info from source
    ep_infos = []
    for ep_idx in range(source.num_episodes):
        ep = source.meta.episodes[ep_idx]
        ep_infos.append({
            "episode_index": ep["episode_index"],
            "from": ep["dataset_from_index"],
            "to": ep["dataset_to_index"],
            "length": ep["length"],
        })

    # Process episodes
    total_frames = 0
    for ep_idx, ep in enumerate(ep_infos):
        ep_from = ep["from"]
        ep_to = ep["to"]

        # Get parquet rows for this episode (subsampled)
        ep_df = df_all.iloc[ep_from:ep_to:FACTOR].reset_index(drop=True)

        # Decode video frames (subsampled) for each camera
        cam_frames = {}
        for cam_name, video_files in cam_dirs.items():
            new_cam = CAM_RENAME.get(cam_name, cam_name)
            # Find the right video file for this episode
            # LeRobot chunks videos - need to find which file contains this episode
            ep_info_full = source.meta.episodes[ep_idx]
            chunk_idx = ep_info_full.get(f"videos/{cam_name}/chunk_index", 0)
            file_idx = ep_info_full.get(f"videos/{cam_name}/file_index", 0)

            # Construct video path
            video_path = vid_dir / cam_name / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.mp4"
            if not video_path.exists():
                # Try alternative naming
                video_path = vid_dir / cam_name / f"chunk-{chunk_idx:03d}" / f"episode_{ep_idx:06d}.mp4"
            if not video_path.exists():
                print(f"    WARN: Video not found for ep {ep_idx} cam {cam_name}")
                print(f"    Tried: {video_path}")
                continue

            frames = decode_video_frames(video_path, subsample=FACTOR)
            cam_frames[new_cam] = frames

        # Add frames to target dataset
        n_frames = len(ep_df)
        for i in range(n_frames):
            frame_dict = {
                "action": ep_df.iloc[i]["action"].astype(np.float32) if hasattr(ep_df.iloc[i]["action"], "astype") else np.array(ep_df.iloc[i]["action"], dtype=np.float32),
                "observation.state": ep_df.iloc[i]["observation.state"].astype(np.float32) if hasattr(ep_df.iloc[i]["observation.state"], "astype") else np.array(ep_df.iloc[i]["observation.state"], dtype=np.float32),
                "task": "Pick object and return to default position",
            }
            for cam_name, frames in cam_frames.items():
                if i < len(frames):
                    frame_dict[cam_name] = frames[i]

            target.add_frame(frame_dict)
            total_frames += 1

        target.save_episode()

        if (ep_idx + 1) % 10 == 0 or ep_idx == source.num_episodes - 1:
            print(f"  Episode {ep_idx + 1}/{source.num_episodes} ({total_frames} frames)")

    print(f"\n  Finalizing dataset...")
    target.finalize()
    print(f"  Result: {target.num_episodes} episodes, {total_frames} frames @ 10fps")

    print(f"  Pushing to HuggingFace...")
    target.push_to_hub()
    print(f"  Done: https://huggingface.co/datasets/{RESAMPLED_REPO}")


def merge_datasets():
    """Merge the resampled 50eps dataset with pick_10 and pick_10_pt2."""
    print()
    print("=" * 60)
    print("Step 2: Merge all datasets")
    print("=" * 60)

    repos = [RESAMPLED_REPO, DATASET_10FPS_1, DATASET_10FPS_2]
    print(f"  Sources: {repos}")
    print(f"  Target:  {MERGED_REPO}")

    cmd = [
        "lerobot-edit-dataset",
        "--repo_id", MERGED_REPO,
        "--operation.type", "merge",
        "--operation.repo_ids", str(repos),
        "--push_to_hub", "true",
    ]
    print(f"\n  Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout[-1000:])
    if result.returncode != 0:
        print(f"  STDERR: {result.stderr[-1000:]}")
        sys.exit(1)
    print(f"\n  Done: https://huggingface.co/datasets/{MERGED_REPO}")


def main():
    parser = argparse.ArgumentParser(description="Prepare ACT training data")
    parser.add_argument("--skip-downsample", action="store_true")
    args = parser.parse_args()

    if not args.skip_downsample:
        downsample_and_rename()
    else:
        print("Skipping downsample (--skip-downsample)")

    merge_datasets()

    print()
    print("=" * 60)
    print("All done!")
    print(f"  Merged dataset: https://huggingface.co/datasets/{MERGED_REPO}")
    print("=" * 60)


if __name__ == "__main__":
    main()
