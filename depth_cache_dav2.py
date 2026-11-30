#!/usr/bin/env python3
"""
Depth Anything V2 (ONNX, CPU) depth-map cache for a video.

The ONNX export is pulled from the GitHub release mirror of
fabio-sim/Depth-Anything-ONNX (no HuggingFace access needed):
  https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx

Output: <cache>/depth_raw.npy  float16 [N, 518, 518]  (relative inverse depth /
disparity, larger = nearer).  Per-frame results are checkpointed so the job can
be interrupted and resumed.

Usage:
  python3 depth_cache_dav2.py VIDEO --cache renders/cache [--model path.onnx]
"""
import argparse
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np

MODEL_URL = ("https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/"
             "v2.0.0/depth_anything_v2_vits.onnx")
IN = 518
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def ensure_model(path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print(f"downloading {MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, path + ".part")
        os.replace(path + ".part", path)
    return path


def count_frames(video):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", video])
    return int(out.decode().strip().split(",")[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--cache", default="renders/cache")
    ap.add_argument("--model", default="renders/cache/models/depth_anything_v2_vits.onnx")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()

    import onnxruntime as ort
    os.makedirs(a.cache, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(ensure_model(a.model), so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    n = count_frames(a.video)
    out_path = os.path.join(a.cache, "depth_raw.npy")
    part_path = out_path + ".partial.npy"
    if os.path.exists(out_path):
        print("cache exists:", out_path)
        return
    store = (np.load(part_path, mmap_mode="r+") if os.path.exists(part_path)
             else np.lib.format.open_memmap(part_path, "w+", np.float16, (n, IN, IN)))
    done_path = part_path + ".done"
    done = int(open(done_path).read()) if os.path.exists(done_path) else 0

    # Decode straight to the 518x518 network resolution (aspect stretched, as the
    # model is resolution-agnostic in practice; we resize back afterwards).
    cmd = ["ffmpeg", "-v", "error", "-i", a.video, "-vf",
           f"select=gte(n\\,{done}),scale={IN}:{IN}:flags=area", "-vsync", "0",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    fb = IN * IN * 3
    t0 = time.time()
    i = done
    while i < n:
        buf = proc.stdout.read(fb)
        if len(buf) < fb:
            break
        x = np.frombuffer(buf, np.uint8).reshape(1, IN, IN, 3).transpose(0, 3, 1, 2)
        x = ((x.astype(np.float32) / 255.0) - MEAN) / STD
        d = sess.run(None, {iname: x})[0][0]
        store[i] = d.astype(np.float16)
        i += 1
        if i % 10 == 0 or i == n:
            store.flush()
            open(done_path, "w").write(str(i))
            el = time.time() - t0
            print(f"{i}/{n}  {el / (i - done):.2f}s/frame", flush=True)
    proc.stdout.close()
    proc.wait()
    store.flush()
    del store
    if i >= n:
        os.replace(part_path, out_path)
        os.remove(done_path)
        print("done ->", out_path)
    else:
        print(f"stopped at {i}/{n}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
