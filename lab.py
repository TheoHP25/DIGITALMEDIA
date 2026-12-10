import argparse, csv, json, subprocess
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("out")

RUNGS = [
    ("h264_1080p_6000k", 1920, 1080, 6000, "h264"),
    ("h264_1080p_3000k", 1920, 1080, 3000, "h264"),
    ("h264_720p_1500k", 1280, 720, 1500, "h264"),
    ("h264_480p_800k", 854, 480, 800, "h264"),
    ("av1_1080p_2000k", 1920, 1080, 2000, "av1"),
]


def run(cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


def video_info(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                        "-show_format", "-show_streams", str(path)],
                       capture_output=True, text=True, check=True)
    d = json.loads(r.stdout)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    num, den = v["avg_frame_rate"].split("/")
    br = v.get("bit_rate") or d["format"]["bit_rate"]
    return {
        "codec": v["codec_name"], "width": v["width"], "height": v["height"],
        "fps": round(float(num) / float(den), 3),
        "bitrate_kbps": round(int(br) / 1000),
    }


def encode(src, name, w, h, kbps, codec, duration, fps):
    dst = OUT / f"{name}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-i", str(src), "-an", "-vf", f"scale={w}:{h}", "-pix_fmt", "yuv420p",
            "-g", str(round(fps * 2))]
    if codec == "h264":
        cmd += ["-c:v", "libx264", "-preset", "medium", "-b:v", f"{kbps}k",
                "-maxrate", f"{int(kbps * 1.5)}k", "-bufsize", f"{kbps * 2}k"]
    else:
        cmd += ["-c:v", "libsvtav1", "-preset", "8", "-b:v", f"{kbps}k"]
    run(cmd + [str(dst)])
    return dst


def score(src, dist, w, h, duration):
    log = f"{dist.stem}_vmaf.json"
    trim = ["-t", str(duration)] if duration else []
    fc = (f"[0:v]scale={w}:{h}:flags=bicubic,setpts=PTS-STARTPTS,format=yuv420p[d];"
          f"[1:v]setpts=PTS-STARTPTS,format=yuv420p[r];"
          f"[d][r]libvmaf=feature=name=psnr:log_fmt=json:log_path={log}:n_threads=4")
    run(["ffmpeg", "-loglevel", "error", "-i", dist.name] + trim +
        ["-i", str(Path(src).resolve()), "-lavfi", fc, "-f", "null", "-"], cwd=OUT)
    m = json.loads((OUT / log).read_text())["pooled_metrics"]
    return round(m["vmaf"]["mean"], 2), round(m["psnr_y"]["mean"], 2)


def plot(rows):
    h264 = sorted([r for r in rows if r["codec"] == "h264"], key=lambda r: r["kbps"])
    av1 = [r for r in rows if r["codec"] == "av1"]
    plt.plot([r["kbps"] for r in h264], [r["vmaf"] for r in h264], "o-", label="H.264")
    plt.plot([r["kbps"] for r in av1], [r["vmaf"] for r in av1], "*", ms=14, label="AV1")
    plt.xlabel("Bitrate (kbit/s)")
    plt.ylabel("VMAF")
    plt.legend()
    plt.grid(alpha=.3)
    plt.savefig(OUT / "rate_vs_vmaf.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--duration", type=float)
    a = ap.parse_args()
    src = Path(a.source)
    OUT.mkdir(exist_ok=True)

    info = video_info(src)
    (OUT / "source_info.json").write_text(json.dumps(info, indent=2))
    print(info)

    rows = []
    for name, w, h, kbps, codec in RUNGS:
        dst = encode(src, name, w, h, kbps, codec, a.duration, info["fps"])
        vmaf, psnr = score(src, dst, info["width"], info["height"], a.duration)
        rows.append({"file": dst.name, "codec": codec, "resolution": f"{w}x{h}",
                     "kbps": video_info(dst)["bitrate_kbps"], "vmaf": vmaf, "psnr_y": psnr})
        print(rows[-1])

    with open(OUT / "results.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    plot(rows)


if __name__ == "__main__":
    main()