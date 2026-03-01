"""ACT inference server — runs on GPU, serves grab actions over HTTP.

Receives camera images + arm state, returns 6-DOF arm actions.
Designed to run on a remote GPU server and be called by robot_sim.py.

Usage:
    python act_server.py --checkpoint /root/act_server/checkpoints/act_lekiwi_5000 --port 8888
"""
import argparse
import base64
import io
import json
import sys
import time

import numpy as np
import torch
import safetensors.torch as st
from flask import Flask, request, jsonify
from lerobot.policies.act.modeling_act import ACTPolicy
from PIL import Image

app = Flask(__name__)

# Globals set at startup
policy = None
device = None
img_mean = None
img_std = None
state_mean = None
state_std = None
action_mean = None
action_std = None
n_action_steps = 10


def decode_image(b64_str):
    """Decode base64 JPEG to numpy array (H, W, 3)."""
    img_bytes = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(img_bytes))
    return np.array(img)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": str(device)})


@app.route("/reset", methods=["POST"])
def reset():
    """Reset the policy's internal state between grab attempts."""
    policy.reset()
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    """Run one inference step.

    Expects JSON:
    {
        "top_image": "<base64 JPEG>",
        "wrist_image": "<base64 JPEG>",
        "arm_state": [6 floats]
    }

    Returns JSON:
    {
        "action": [6 floats]
    }
    """
    data = request.get_json()

    top_img = decode_image(data["top_image"])
    wrist_img = decode_image(data["wrist_image"])
    arm_state = np.array(data["arm_state"], dtype=np.float32)

    # Normalize inputs
    top_t = torch.from_numpy(top_img).float().permute(2, 0, 1).to(device) / 255.0
    top_t = (top_t - img_mean) / img_std
    wrist_t = torch.from_numpy(wrist_img).float().permute(2, 0, 1).to(device) / 255.0
    wrist_t = (wrist_t - img_mean) / img_std
    state_t = torch.from_numpy(arm_state).float().to(device)
    state_t = (state_t - state_mean) / (state_std + 1e-8)

    batch = {
        "observation.images.top": top_t.unsqueeze(0),
        "observation.images.wrist": wrist_t.unsqueeze(0),
        "observation.state": state_t.unsqueeze(0),
    }

    with torch.no_grad():
        action_norm = policy.select_action(batch)

    action = action_norm.squeeze(0) * (action_std + 1e-8) + action_mean
    action_np = action.cpu().numpy().tolist()

    return jsonify({"action": action_np})


def main():
    global policy, device, img_mean, img_std, state_mean, state_std
    global action_mean, action_std, n_action_steps

    parser = argparse.ArgumentParser(description="ACT inference server")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--port", type=int, default=8888)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--n-action-steps", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    n_action_steps = args.n_action_steps
    device = args.device

    print(f"[ACT Server] Loading policy from {args.checkpoint}...")
    sys.stdout.flush()

    policy = ACTPolicy.from_pretrained(args.checkpoint)
    policy.config.n_action_steps = n_action_steps
    policy = policy.to(device)
    policy.eval()

    # Load normalization stats
    pre_stats = st.load_file(
        f"{args.checkpoint}/policy_preprocessor_step_3_normalizer_processor.safetensors")
    post_stats = st.load_file(
        f"{args.checkpoint}/policy_postprocessor_step_0_unnormalizer_processor.safetensors")

    img_mean = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1).to(device)
    img_std = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1).to(device)
    state_mean = pre_stats["observation.state.mean"].to(device)
    state_std = pre_stats["observation.state.std"].to(device)
    action_mean = post_stats["action.mean"].to(device)
    action_std = post_stats["action.std"].to(device)

    print(f"[ACT Server] Policy loaded on {device}")
    print(f"[ACT Server] n_action_steps={n_action_steps}")
    print(f"[ACT Server] Starting on {args.host}:{args.port}")
    sys.stdout.flush()

    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
