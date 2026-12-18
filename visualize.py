import argparse

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import UnlabeledImageDataset
from model import Autoencoder


def show(rows, title, model_number, save_to_png):
    plt.figure(figsize=(9, 1.4 * len(rows)))
    for r, (label, batch) in enumerate(rows):
        for i, item in enumerate(batch[:9]):
            plt.subplot(len(rows), 9, r * 9 + i + 1)
            plt.imshow(item.transpose(1, 2, 0).clip(0, 1))
            plt.axis("off")
            if i == 4:
                plt.title(label, fontsize=12)
    plt.suptitle(title)
    plt.subplots_adjust(hspace=0.3)
    #plt.subplots_adjust(left=0, bottom=0, right=1, top=0.88, wspace=0, hspace=0)
    if save_to_png:
        plt.savefig(f'plot-model-{model_number}.png')
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("epoch", type=int, help="epoch number as printed (1-based)")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--latent-dim", type=int, default=1024)
    parser.add_argument("--random", action="store_true", help="decode random latent vectors")
    parser.add_argument("--rows", type=int, default=1, help="rows for --random")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save", action='store_true')
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    idx = args.epoch - 1
    if args.seed is not None:
        torch.manual_seed(args.seed)

    model = Autoencoder(latent_dim=args.latent_dim).to(device)
    model.decoder.load_state_dict(
        torch.load(f"{args.checkpoint_dir}/decoder_{idx}.pt", map_location=device)
    )

    with torch.no_grad():
        if args.random:
            model.encoder.load_state_dict(
                torch.load(f"{args.checkpoint_dir}/encoder_{idx}.pt", map_location=device)
            )
            model.eval()
            dataset = UnlabeledImageDataset("frames", transform=transforms.ToTensor())
            loader = DataLoader(dataset, batch_size=1024, shuffle=True, num_workers=0)
            z_real = model.encoder(next(iter(loader)).to(device))
            mu, sigma = z_real.mean(0), z_real.std(0)
            z = mu + sigma * torch.randn(9 * args.rows, args.latent_dim, device=device)
            out = model.decoder(z).cpu().numpy()
            rows = [
                ("Random" if r == 0 else "", out[r * 9 : (r + 1) * 9])
                for r in range(args.rows)
            ]
        else:
            model.encoder.load_state_dict(
                torch.load(f"{args.checkpoint_dir}/encoder_{idx}.pt", map_location=device)
            )
            model.eval()
            dataset = UnlabeledImageDataset(
                "frames", transform=transforms.ToTensor()
            )
            loader = DataLoader(dataset, batch_size=9, shuffle=True, num_workers=0)
            img = next(iter(loader)).to(device)
            recon = model(img)
            rows = [
                ("Original", img.cpu().numpy()),
                ("Reconstructed", recon.cpu().numpy()),
            ]

    show(rows, f"Epoch {args.epoch}", args.epoch, args.save)


if __name__ == "__main__":
    main()