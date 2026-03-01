import os, time, subprocess
WATCH_DIR = "/root/outputs/act_so101_pick/checkpoints"
REPO_ID = "Oiki123/act_so101_pick"
HF_CLI = "/root/train_env/bin/huggingface-cli"
uploaded = set()
print("Watching for checkpoints...", flush=True)
while True:
    if os.path.exists(WATCH_DIR):
        for d in sorted(os.listdir(WATCH_DIR)):
            if d == "last":
                continue
            ckpt_path = os.path.join(WATCH_DIR, d)
            model_dir = os.path.join(ckpt_path, "pretrained_model")
            if os.path.isdir(model_dir) and d not in uploaded:
                config_file = os.path.join(model_dir, "config.json")
                if os.path.exists(config_file):
                    print(f"Uploading checkpoint: {d}", flush=True)
                    try:
                        result = subprocess.run(
                            [HF_CLI, "upload", REPO_ID, ckpt_path, d, "--repo-type", "model"],
                            capture_output=True, text=True, timeout=300
                        )
                        if result.returncode == 0:
                            print(f"Uploaded {d} successfully!", flush=True)
                            uploaded.add(d)
                        else:
                            print(f"Upload failed for {d}: {result.stderr}", flush=True)
                    except Exception as e:
                        print(f"Error uploading {d}: {e}", flush=True)
    result = subprocess.run(["pgrep", "-f", "lerobot-train"], capture_output=True)
    if result.returncode != 0 and uploaded:
        final = "/root/outputs/act_so101_pick"
        if "final" not in uploaded:
            print("Uploading final model...", flush=True)
            try:
                r = subprocess.run(
                    [HF_CLI, "upload", REPO_ID, final, ".", "--repo-type", "model"],
                    capture_output=True, text=True, timeout=600
                )
                if r.returncode == 0:
                    print("Final model uploaded!", flush=True)
                    uploaded.add("final")
                else:
                    print(f"Final upload failed: {r.stderr}", flush=True)
            except Exception as e:
                print(f"Error: {e}", flush=True)
        print("Training done. Exiting watcher.", flush=True)
        break
    time.sleep(30)
