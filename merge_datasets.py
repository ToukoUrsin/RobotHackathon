"""Merge Shrek0/pick_10 and Shrek0/pick_10_pt2 into a single LeRobot v3.0 dataset."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, upload_folder

REPO_A = "Shrek0/pick_10"
REPO_B = "Shrek0/pick_10_pt2"
OUTPUT_REPO = "Oiki123/pick_30_combined"
LOCAL_DIR = Path("/root/pick_30_combined")


def dl(repo_id: str, filename: str) -> Path:
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))


def main():
    if LOCAL_DIR.exists():
        shutil.rmtree(LOCAL_DIR)
    LOCAL_DIR.mkdir(parents=True)

    # --- Load data ---
    # A: 10 eps, 2000 frames, 1 file
    data_a = pd.read_parquet(dl(REPO_A, "data/chunk-000/file-000.parquet"))
    eps_a = pd.read_parquet(dl(REPO_A, "meta/episodes/chunk-000/file-000.parquet"))

    # B: 20 eps, 4000 frames, 2 files
    data_b = pd.concat([
        pd.read_parquet(dl(REPO_B, "data/chunk-000/file-000.parquet")),
        pd.read_parquet(dl(REPO_B, "data/chunk-000/file-001.parquet")),
    ], ignore_index=True)
    eps_b = pd.concat([
        pd.read_parquet(dl(REPO_B, "meta/episodes/chunk-000/file-000.parquet")),
        pd.read_parquet(dl(REPO_B, "meta/episodes/chunk-000/file-001.parquet")),
    ], ignore_index=True)

    # Renumber B: shift episode and global indices
    n_eps_a = 10
    n_frames_a = len(data_a)
    data_b["episode_index"] += n_eps_a
    data_b["index"] += n_frames_a
    eps_b["episode_index"] += n_eps_a

    data_all = pd.concat([data_a, data_b], ignore_index=True)
    eps_all = pd.concat([eps_a, eps_b], ignore_index=True)

    total_episodes = 30
    total_frames = len(data_all)
    assert total_frames == 6000
    print(f"Combined: {total_episodes} episodes, {total_frames} frames")

    # --- Write 3 data+episode files aligned with video files ---
    # file-000: A (eps 0-9, 2000 frames)
    # file-001: B first half (eps 10-19, 2000 frames)
    # file-002: B second half (eps 20-29, 2000 frames)
    data_dir = LOCAL_DIR / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    eps_dir = LOCAL_DIR / "meta" / "episodes" / "chunk-000"
    eps_dir.mkdir(parents=True)

    slices = [
        (0, 10, 0),   # eps 0-9 -> file 0
        (10, 20, 1),  # eps 10-19 -> file 1
        (20, 30, 2),  # eps 20-29 -> file 2
    ]
    for ep_start, ep_end, file_idx in slices:
        mask = (data_all["episode_index"] >= ep_start) & (data_all["episode_index"] < ep_end)
        data_all[mask].to_parquet(data_dir / f"file-{file_idx:03d}.parquet", index=False)

        ep_mask = (eps_all["episode_index"] >= ep_start) & (eps_all["episode_index"] < ep_end)
        ep_slice = eps_all[ep_mask].copy()
        for col in ep_slice.columns:
            if "file_index" in col:
                ep_slice[col] = file_idx
        ep_slice.to_parquet(eps_dir / f"file-{file_idx:03d}.parquet", index=False)
        print(f"  file-{file_idx:03d}: eps {ep_start}-{ep_end-1} ({mask.sum()} frames)")

    # --- tasks.parquet ---
    tasks = pd.DataFrame({"task_index": [0]}, index=["pick_object"])
    tasks.to_parquet(LOCAL_DIR / "meta" / "tasks.parquet")

    # --- stats.json ---
    combined_stats = {}
    for col in ["action", "observation.state"]:
        vals = np.stack(data_all[col].values)
        combined_stats[col] = {
            "min": vals.min(axis=0).tolist(),
            "max": vals.max(axis=0).tolist(),
            "mean": vals.mean(axis=0).tolist(),
            "std": vals.std(axis=0).tolist(),
            "count": [len(vals)],
            "q01": np.quantile(vals, 0.01, axis=0).tolist(),
            "q10": np.quantile(vals, 0.10, axis=0).tolist(),
            "q50": np.quantile(vals, 0.50, axis=0).tolist(),
            "q90": np.quantile(vals, 0.90, axis=0).tolist(),
            "q99": np.quantile(vals, 0.99, axis=0).tolist(),
        }
    for col in ["timestamp", "frame_index", "episode_index", "index", "task_index"]:
        vals = data_all[col].values.astype(np.float64).reshape(-1, 1)
        combined_stats[col] = {
            "min": vals.min(axis=0).tolist(),
            "max": vals.max(axis=0).tolist(),
            "mean": vals.mean(axis=0).tolist(),
            "std": vals.std(axis=0).tolist(),
            "count": [len(vals)],
            "q01": np.quantile(vals, 0.01, axis=0).tolist(),
            "q10": np.quantile(vals, 0.10, axis=0).tolist(),
            "q50": np.quantile(vals, 0.50, axis=0).tolist(),
            "q90": np.quantile(vals, 0.90, axis=0).tolist(),
            "q99": np.quantile(vals, 0.99, axis=0).tolist(),
        }
    (LOCAL_DIR / "meta" / "stats.json").write_text(json.dumps(combined_stats, indent=2))

    # --- info.json ---
    info = json.loads(dl(REPO_A, "meta/info.json").read_text())
    info["total_episodes"] = total_episodes
    info["total_frames"] = total_frames
    info["chunks_size"] = 2000
    info["splits"] = {"train": f"0:{total_episodes}"}
    (LOCAL_DIR / "meta" / "info.json").write_text(json.dumps(info, indent=2))

    # --- Copy video files ---
    # A's single video -> file-000, B's two videos -> file-001, file-002
    video_map = [
        (REPO_A, "chunk-000/file-000.mp4", "file-000.mp4"),
        (REPO_B, "chunk-000/file-000.mp4", "file-001.mp4"),
        (REPO_B, "chunk-000/file-001.mp4", "file-002.mp4"),
    ]
    for cam in ["observation.images.front", "observation.images.wrist"]:
        vid_dir = LOCAL_DIR / "videos" / cam / "chunk-000"
        vid_dir.mkdir(parents=True)
        for repo, src_file, dst_file in video_map:
            src = dl(repo, f"videos/{cam}/{src_file}")
            shutil.copy2(src, vid_dir / dst_file)
            print(f"  {cam} {dst_file}: from {repo}")

    # --- Upload ---
    print(f"\nUploading to {OUTPUT_REPO}...")
    upload_folder(
        folder_path=str(LOCAL_DIR),
        repo_id=OUTPUT_REPO,
        repo_type="dataset",
        create_pr=False,
    )
    print(f"Done! https://huggingface.co/datasets/{OUTPUT_REPO}")


if __name__ == "__main__":
    main()
