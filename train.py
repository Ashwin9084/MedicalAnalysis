"""Train a model on ChestMNIST from the command line.

Examples (run from the MedicalAnalysis folder):
    python train.py --help
    python train.py --model linear --epochs 3
    python train.py --model cnn --epochs 5 --lr 1e-3
"""
import argparse
import os

import torch

from utils.data_loader import ROOT, load_images, make_loaders
from utils.models import build_model, init_head_, n_params, save_checkpoint, MODELS
from utils.training import get_device, fit, evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Train a chest X-ray classifier on ChestMNIST.")
    parser.add_argument("--model", choices=list(MODELS), default="cnn", help="which model to train")
    parser.add_argument("--epochs", type=int, default=5, help="passes over the training set")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate for Adam")
    parser.add_argument("--batch-size", type=int, default=128, help="training images per step")
    parser.add_argument("--seed", type=int, default=0, help="random seed, for repeatable runs")
    parser.add_argument("--out", default="outputs/checkpoints", help="folder for the saved model")
    return parser.parse_args()

if __name__ ==  "__main__":
    args = parse_args()
    print("settings:", vars(args))
    torch.manual_seed(args.seed)
    
    device = get_device() ## "cuda" or "cpu"
    args.device = device 
    
    ## 1. data
    d = load_images()
    train_loader, val_loader, test_loader = make_loaders(d, batch_size=args.batch_size)
    
    ## 2. Models
    model = build_model(args.model) ## building the instance of the class
    prevelance = torch.tensor(d['train_y'], dtype=torch.float32).mean(dim = 0)
    init_head_(model, prevelance)
    print(f'{args.model}: {n_params(model)}, paramaters are training on device: {device}')

    ## 3. model training
    minutes = fit(model, train_loader, val_loader, epochs=args.epochs, lr=args.lr, device = device)

    ## 4 test and save
    _, test_auroc = evaluate(model, test_loader, device=device)
    out_dir = os.path.join(ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{args.model}.pt") ## path_we_had+"cnn".pt
    save_checkpoint(model, args.model, path, test_auroc=test_auroc, epochs=args.epochs, lr=args.lr)
    
    print(f"test AUROC {test_auroc:.3f} | {minutes:.1f} min | saved to {path}") 