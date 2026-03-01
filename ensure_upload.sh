#!/bin/bash
# Safety net: restarts watcher if it dies, and does a final upload when training ends
while true; do
    # Check if watcher is running
    if ! pgrep -f upload_checkpoints.py > /dev/null 2>&1; then
        # Check if training is still running
        if pgrep -f lerobot-train > /dev/null 2>&1; then
            echo "$(date): Watcher died, restarting..." >> /root/ensure_upload.log
            nohup python3 /root/upload_checkpoints.py >> /root/upload.log 2>&1 &
        else
            # Training done, watcher done — do a final safety upload of everything
            echo "$(date): Training complete. Running final upload of all checkpoints..." >> /root/ensure_upload.log
            for ckpt in /root/outputs/act_so101_pick/checkpoints/0*/; do
                name=$(basename "$ckpt")
                echo "$(date): Uploading $name..." >> /root/ensure_upload.log
                /root/train_env/bin/huggingface-cli upload Oiki123/act_so101_pick "$ckpt" "$name" --repo-type model >> /root/ensure_upload.log 2>&1
            done
            # Upload the final model that lerobot pushes
            echo "$(date): Uploading final model..." >> /root/ensure_upload.log
            /root/train_env/bin/huggingface-cli upload Oiki123/act_so101_pick /root/outputs/act_so101_pick . --repo-type model >> /root/ensure_upload.log 2>&1
            echo "$(date): All done!" >> /root/ensure_upload.log
            break
        fi
    fi
    sleep 60
done
