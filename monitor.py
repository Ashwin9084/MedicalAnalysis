import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")                      # draw into a file, no window: scripts often run without a screen
import matplotlib.pyplot as plt
import numpy as np

from utils.data_loader import ROOT, load_images
from utils.metrics import chi2_statistic, ks_statistic, mean_auroc, top_finding_counts
from utils.models import load_checkpoint
from utils.preprocessing import darker, noisy, patient_mix
from utils.training import get_device, predict

def parse_args():
    parser = argparse.ArgumentParser(description="Simulate 30 days of X-rays and track label-free drift signals.")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/cnn.pt", help="model saved by train.py")
    parser.add_argument("--days", type=int, default=30, help="days in the simulated stream")
    parser.add_argument("--per-day", type=int, default=500, help="X-rays arriving per day")
    parser.add_argument("--window", type=int, default=7, help="days pooled into each window (paper: 30)")
    parser.add_argument("--sample-size", type=int, default=2500, help="X-rays drawn from each window (paper: 2,500)")
    parser.add_argument("--n-samples", type=int, default=20, help="resamples per window, averaged (paper: 20)")
    parser.add_argument("--min-size", type=int, default=150, help="skip windows with fewer X-rays (paper: 150)")
    parser.add_argument("--seed", type=int, default=1, help="random seed for the stream and the resampling")
    parser.add_argument("--out", default="outputs", help="folder for figures/ and results/")
    return parser.parse_args()

def simulate_stream(test_x, test_y, finding_index, days=30, per_day=500, seed=1):
    """Lecture 3's stream: normal, then a darkening scanner, then a noisier detector, then a new patient mix."""
    rng = np.random.default_rng(seed)
    stream = []
    for day in range(1, days + 1):
        if day <= 24:
            idx = rng.choice(len(test_x), per_day, replace=False)
            imgs, labels = test_x[idx], test_y[idx]
            if 9 <= day <= 16:
                imgs = darker(imgs, factor=1 - 0.045 * (day - 8))       # 4.5% darker each day
            elif day >= 17:
                imgs = noisy(imgs, sigma=5 * (day - 16), seed=day)      # noise grows from 5 to 40
        else:
            imgs, labels = patient_mix(test_x, test_y, finding_index, rate=0.4, n=per_day, seed=day)
        stream.append((imgs, labels))
    return stream


def main():
    args = parse_args()
    print("settings:", vars(args))
    rng = np.random.default_rng(args.seed)
    device = get_device()
    
    # 1 the model and the reference: data we trust
    d = load_images()
    model, info = load_checkpoint(os.path.join(ROOT, args.checkpoint), device)
    print(f"loaded {info['model']} (test AUROC {info['test_auroc']:.3f})")
    
    ref_brightness = d["val_x"].mean(axis=(1, 2))
    ref_probs = predict(model, d["val_x"], device)
    ref_counts = top_finding_counts(ref_probs)  
    
    
    ## 2. getting the stream
    stream = simulate_stream(d["test_x"], d["test_y"], d["LABELS"].index("effusion"),
                             days=args.days, per_day=args.per_day, seed=args.seed)
      
    scored = [(imgs.mean(axis=(1, 2)), predict(model, imgs, device), labels) for imgs, labels in stream]
    
    ## 3. drift analysis with sliding window
    log = []
    
    for day in range(1, args.days + 1):
        
        ## earlier we were looking at scored[day] in teh notebook 
        
        window = scored[max(0, day - args.window):day] ## window size is 7 
        
        bright = np.concatenate([w[0] for w in window]) ### 3500 elements 
        probs = np.concatenate([w[1] for w in window]) ### 3500 elements 
        labels = np.concatenate([w[2] for w in window]) ### 3500 elements 
        
        if len(bright) < args.min_size:
            continue
        
        
        ks_img, ks_out, chi2 = [], [], []
        for _ in range(args.n_samples): ## 20 samples
            idx = rng.choice(len(bright), args.sample_size, replace=True)
            ks_img.append(ks_statistic(ref_brightness, bright[idx]))
            ks_out.append(np.mean([ks_statistic(ref_probs[:, k], probs[idx, k]) for k in range(probs.shape[1])]))
            chi2.append(chi2_statistic(ref_counts, top_finding_counts(probs[idx])))   
            
        log.append({"day": day, "window_size": len(bright),
                        "brightness_ks": np.mean(ks_img), "outputs_ks": np.mean(ks_out),
                        "top_finding_chi2": np.mean(chi2),
                        "true_auroc": mean_auroc(probs, labels)})   
                
        print(f"day {day:2d} | {len(bright):5d} X-rays | brightness KS {log[-1]['brightness_ks']:.3f} | "
              f"outputs KS {log[-1]['outputs_ks']:.3f} | chi2 {log[-1]['top_finding_chi2']:8.1f} | "
              f"AUROC {log[-1]['true_auroc']:.3f}")
        
        
    # 4. save the numbers and the picture
        tag = f"w{args.window}_k{args.sample_size}"
        res_dir, fig_dir = os.path.join(ROOT, args.out, "results"), os.path.join(ROOT, args.out, "figures")
        os.makedirs(res_dir, exist_ok=True)
        os.makedirs(fig_dir, exist_ok=True)

        csv_path = os.path.join(res_dir, f"monitor_{tag}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log[0]))
            writer.writeheader()
            writer.writerows(log)

        days = [r["day"] for r in log]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        ax1.plot(days, [r["brightness_ks"] for r in log], marker="o", label="brightness KS (image)")
        ax1.plot(days, [r["outputs_ks"] for r in log], marker="o", label="outputs KS (model)")
        ax1.set_ylabel("drift signal (no labels needed)")
        ax1.legend()
        ax2.plot(days, [r["true_auroc"] for r in log], marker="o", color="black")
        ax2.set_ylabel("true AUROC (needs labels)")
        ax2.set_xlabel("day")
        for ax in (ax1, ax2):
            ax.axvspan(8.5, 16.5, color="gold", alpha=0.18)
            ax.axvspan(16.5, 24.5, color="red", alpha=0.10)
            ax.axvspan(24.5, args.days + 0.5, color="purple", alpha=0.10)
        ax1.set_title(f"window {args.window} days, resampled to {args.sample_size} x {args.n_samples}")
        plt.tight_layout()
        fig_path = os.path.join(fig_dir, f"monitor_{tag}.png")
        plt.savefig(fig_path, dpi=120)
        print(f"saved {csv_path}\nsaved {fig_path}")


if __name__ == "__main__":
    main()
