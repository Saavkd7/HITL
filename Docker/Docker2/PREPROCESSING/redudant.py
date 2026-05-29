"""
deduplicate_dataset.py — Second-Pass Redundancy Filter (IID Enforcement)
=========================================================================
Compares every image in a folder against every other to find and remove
SEMANTIC redundancy, producing a cleaner, more IID-like dataset.

WHY THIS IS BETTER THAN PIXEL-FLATTENING:
   - Uses DEEP embeddings (MobileNetV3), not raw grayscale pixels.
     Raw pixels measure lighting; embeddings measure CONTENT.
   - TRANSITIVE grouping: if A≈B≈C, it keeps ONE and flags the other two.
     Pair-detection alone would only report 3 redundant pairs without
     telling you which single image to keep.
   - SAFE by default: moves redundant images to a "_redundant" subfolder
     instead of deleting them (use --delete to remove permanently).
   - Memory-aware: optional block processing for very large datasets.

USAGE:
   # Dry run (only report, touch nothing)
   python deduplicate_dataset.py --dir ./frames --dry-run

   # Move redundants to ./frames/_redundant/
   python deduplicate_dataset.py --dir ./frames --similarity 0.92

   # Permanently delete redundants
   python deduplicate_dataset.py --dir ./frames --similarity 0.92 --delete
"""
import os
import shutil
import argparse
import numpy as np
from pathlib import Path

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms


# ════════════════════════════════════════════════════════════════
#  DEEP EMBEDDING (same backbone as the extractor → consistency)
# ════════════════════════════════════════════════════════════════
class FrameEmbedder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"--> [EMBEDDER] MobileNetV3-Small on {self.device.upper()}")
        net = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        )
        net.classifier = nn.Identity()
        net.eval()
        self.net = net.to(self.device)
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def embed_path(self, img_path: str) -> np.ndarray:
        frame = cv2.imread(img_path)
        if frame is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t = self.preprocess(rgb).unsqueeze(0).to(self.device)
        feat = self.net(t).squeeze(0)
        feat = torch.nn.functional.normalize(feat, p=2, dim=0)
        return feat.cpu().numpy().astype(np.float32)


# ════════════════════════════════════════════════════════════════
#  TRANSITIVE DEDUPLICATION (Union-Find / connected components)
# ════════════════════════════════════════════════════════════════
class UnionFind:
    """
    Groups images into clusters of mutual redundancy.
    If A≈B and B≈C, then {A,B,C} become one group — even if A and C
    are not directly above threshold. This captures gradual drift.
    """
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # path compression
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


# ════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════
def deduplicate(directory: str, similarity: float,
                dry_run: bool, delete: bool, keep_strategy: str):

    folder = Path(directory)
    exts = ('.png', '.jpg', '.jpeg', '.bmp')
    files = sorted([f for f in folder.iterdir()
                    if f.suffix.lower() in exts and f.is_file()])

    if len(files) < 2:
        print("⚠️  Need at least 2 images. Nothing to do.")
        return

    print("=" * 60)
    print(f"📁 Directory: {folder.resolve()}")
    print(f"   Images:     {len(files)}")
    print(f"   Threshold:  {similarity} (cosine)")
    print(f"   Mode:       {'DRY RUN' if dry_run else ('DELETE' if delete else 'MOVE')}")
    print("=" * 60)

    # ── 1. Embed every image ─────────────────────────────────────
    embedder = FrameEmbedder()
    embeddings = []
    valid_files = []
    for i, f in enumerate(files):
        emb = embedder.embed_path(str(f))
        if emb is None:
            print(f"   ⚠️  Skipping unreadable: {f.name}")
            continue
        embeddings.append(emb)
        valid_files.append(f)
        if (i + 1) % 50 == 0:
            print(f"   embedded {i+1}/{len(files)}...")

    E = np.stack(embeddings)          # (N, D), already L2-normalized
    n = len(valid_files)
    print(f"   ✅ Embedded {n} images (dim={E.shape[1]})")

    # ── 2. Full cosine similarity (dot product, since L2-normalized) ──
    # For very large N you could block this; for a few thousand it's fine.
    print("   computing similarity matrix...")
    sim = E @ E.T                     # (N, N)
    np.fill_diagonal(sim, 0.0)

    # ── 3. Union-Find over redundant pairs ───────────────────────
    uf = UnionFind(n)
    pair_count = 0
    iu = np.triu_indices(n, k=1)      # upper triangle only
    for i, j in zip(*iu):
        if sim[i, j] >= similarity:
            uf.union(i, j)
            pair_count += 1

    # ── 4. Build groups ──────────────────────────────────────────
    groups = {}
    for idx in range(n):
        root = uf.find(idx)
        groups.setdefault(root, []).append(idx)

    redundant_groups = {r: m for r, m in groups.items() if len(m) > 1}

    # ── 5. Decide which to keep per group ────────────────────────
    to_remove = []
    for root, members in redundant_groups.items():
        if keep_strategy == "first":
            # Keep the first (alphabetically/temporally earliest)
            keep = min(members, key=lambda x: valid_files[x].name)
        else:  # "centroid": keep the most representative of the group
            sub = E[members]                       # (G, D)
            centroid = sub.mean(axis=0)
            centroid /= (np.linalg.norm(centroid) + 1e-9)
            sims_to_centroid = sub @ centroid
            keep = members[int(np.argmax(sims_to_centroid))]
        for m in members:
            if m != keep:
                to_remove.append(m)

    # ── 6. Report ────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print(f"🔍 RESULTS")
    print(f"   Redundant pairs found:      {pair_count}")
    print(f"   Redundant groups:           {len(redundant_groups)}")
    print(f"   Images flagged for removal: {len(to_remove)}")
    print(f"   Images that will remain:    {n - len(to_remove)}")
    print("-" * 60)

    if redundant_groups:
        print("\nRedundant groups (keeping one per group):")
        for root, members in list(redundant_groups.items())[:15]:  # cap output
            names = [valid_files[m].name for m in members]
            print(f"   • {len(members)} similar: {', '.join(names[:4])}"
                  + (" ..." if len(names) > 4 else ""))
        if len(redundant_groups) > 15:
            print(f"   ... and {len(redundant_groups) - 15} more groups")
    else:
        print("\n✅ No redundancy above threshold. Dataset is already diverse.")

    # ── 7. Apply action ──────────────────────────────────────────
    if dry_run:
        print("\n[DRY RUN] No files were touched. "
              "Re-run without --dry-run to apply.")
        return

    if not to_remove:
        return

    if delete:
        for m in to_remove:
            valid_files[m].unlink()
        print(f"\n🗑️  Deleted {len(to_remove)} redundant images.")
    else:
        redundant_dir = folder / "_redundant"
        redundant_dir.mkdir(exist_ok=True)
        for m in to_remove:
            shutil.move(str(valid_files[m]),
                        str(redundant_dir / valid_files[m].name))
        print(f"\n📦 Moved {len(to_remove)} redundant images to {redundant_dir}")
        print("   Review them; delete the folder when satisfied.")

    print(f"\n🏁 Final clean dataset: {n - len(to_remove)} images")


def main():
    ap = argparse.ArgumentParser(
        description="Remove redundant images using deep embeddings + transitive grouping."
    )
    ap.add_argument("--dir",        required=True, help="Folder of images")
    ap.add_argument("--similarity", type=float, default=0.92,
                    help="Cosine ceiling. Higher = only near-duplicates removed")
    ap.add_argument("--dry-run",    action="store_true",
                    help="Report only; touch nothing")
    ap.add_argument("--delete",     action="store_true",
                    help="Permanently delete (default: move to _redundant/)")
    ap.add_argument("--keep", choices=["first", "centroid"], default="centroid",
                    help="Which image to keep per group (default: most representative)")
    args = ap.parse_args()

    deduplicate(
        directory=args.dir,
        similarity=args.similarity,
        dry_run=args.dry_run,
        delete=args.delete,
        keep_strategy=args.keep
    )


if __name__ == "__main__":
    main()
