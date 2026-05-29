"""
extract_diverse_frames.py — Decorrelated Frame Extractor for Water Detection
=============================================================================
Extracts visually DIVERSE frames from a video so the resulting image set
is as close to IID as possible from a single source.

⚠️ Honest note on "IID": frames from one video are never truly Independent
   and Identically Distributed — they are temporally correlated and come from
   the same scene distribution. This script produces the practical equivalent:
   a DECORRELATED, DIVERSE subset by (1) enforcing a minimum temporal stride
   and (2) rejecting frames whose deep embedding is too similar to ANY frame
   already kept (not just the previous one → maximizes global diversity).

PIPELINE:
   video → [min stride gate] → [MobileNetV3 embedding]
         → [cosine distance vs ALL kept frames] → keep if distinct enough

USAGE:
   python extract_diverse_frames.py --video input.mp4 --output ./frames
   python extract_diverse_frames.py --video input.mp4 --output ./frames \\
          --min-stride 8 --similarity 0.88 --max-frames 500
"""
import os
import cv2
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms


# ════════════════════════════════════════════════════════════════
#  DEEP EMBEDDING EXTRACTOR (MobileNetV3-Small — light, ~5MB)
# ════════════════════════════════════════════════════════════════
class FrameEmbedder:
    """
    Wraps MobileNetV3-Small as a feature extractor.
    Produces a 576-dim embedding per frame from the penultimate layer.
    Chosen because it is fast on CPU and tiny on GPU — perfect for a
    pre-processing pass over thousands of frames.
    """

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"--> [EMBEDDER] Loading MobileNetV3-Small on {self.device.upper()}")

        # Pretrained on ImageNet — generic visual features are enough
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        # Drop the classifier head → keep the feature extractor + pooling
        net.classifier = nn.Identity()
        net.eval()
        self.net = net.to(self.device)

        # Standard ImageNet preprocessing
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    @torch.no_grad()
    def embed(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return an L2-normalized embedding for a BGR frame."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.preprocess(frame_rgb).unsqueeze(0).to(self.device)
        feat = self.net(tensor).squeeze(0)
        # L2 normalize → cosine similarity becomes a simple dot product
        feat = torch.nn.functional.normalize(feat, p=2, dim=0)
        return feat.cpu().numpy().astype(np.float32)


# ════════════════════════════════════════════════════════════════
#  DIVERSITY SELECTOR
# ════════════════════════════════════════════════════════════════
class DiversitySelector:
    """
    Keeps a running set of accepted embeddings. A new frame is accepted
    only if its MAXIMUM cosine similarity against ALL kept frames is below
    the similarity threshold (i.e., it is sufficiently NEW).

    Comparing against ALL kept frames (not just the last) is what gives
    global diversity — it prevents slow drift back into already-seen scenes.
    """

    def __init__(self, similarity_threshold: float = 0.88):
        self.threshold = similarity_threshold
        self.kept_embeddings = []   # list of (D,) arrays

    def is_diverse(self, embedding: np.ndarray) -> bool:
        if not self.kept_embeddings:
            return True
        # Stack kept embeddings → (K, D); cosine sim = dot product (already L2 norm)
        kept = np.stack(self.kept_embeddings)          # (K, D)
        sims = kept @ embedding                        # (K,) cosine similarities
        max_sim = float(np.max(sims))
        # Accept only if NOT too similar to anything seen so far
        return max_sim < self.threshold

    def accept(self, embedding: np.ndarray):
        self.kept_embeddings.append(embedding)


# ════════════════════════════════════════════════════════════════
#  MAIN EXTRACTION
# ════════════════════════════════════════════════════════════════
def extract(video_path: str, output_dir: str,
            min_stride: int, similarity: float,
            max_frames: int, quality_filter: bool):

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"❌ Cannot open video: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s   = total_frames / fps

    # If user passed min_stride <= 0, derive it from FPS (≈ 3 frames/sec ceiling)
    if min_stride <= 0:
        min_stride = max(1, int(fps / 3))

    print("=" * 60)
    print(f"🎬 VIDEO: {os.path.basename(video_path)}")
    print(f"   Duration:    {duration_s:.1f}s @ {fps:.1f} FPS")
    print(f"   Total frames:{total_frames}")
    print(f"   Min stride:  {min_stride} (skip near-neighbors)")
    print(f"   Similarity:  {similarity} (reject if cos-sim above this)")
    print(f"   Max frames:  {max_frames}")
    print("=" * 60)

    embedder = FrameEmbedder()
    selector = DiversitySelector(similarity_threshold=similarity)

    frame_idx = 0
    saved     = 0
    evaluated = 0
    skipped_quality = 0

    while frame_idx < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        # ── Optional quality gate: drop dark / blurry / blank frames ──
        if quality_filter:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray))
            sharpness  = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if brightness < 20 or sharpness < 30:
                skipped_quality += 1
                frame_idx += min_stride
                continue

        # ── Deep embedding + diversity check ──
        emb = embedder.embed(frame)
        evaluated += 1

        if selector.is_diverse(emb):
            selector.accept(emb)
            filename = output / f"frame_{saved:05d}.jpg"
            cv2.imwrite(str(filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
            print(f"  ✅ [{saved}] saved (src frame {frame_idx}, "
                  f"{frame_idx/fps:.1f}s)")

            if saved >= max_frames:
                print(f"\n⏹  Reached max_frames limit ({max_frames}). Stopping.")
                break

        # Always advance by at least min_stride (the "minimum stride" of the hybrid)
        frame_idx += min_stride

    cap.release()

    print("\n" + "=" * 60)
    print(f"🏁 EXTRACTION COMPLETE")
    print(f"   Frames evaluated (embedded): {evaluated}")
    print(f"   Skipped by quality gate:     {skipped_quality}")
    print(f"   Diverse frames SAVED:        {saved}")
    if evaluated > 0:
        print(f"   Acceptance rate:             {100*saved/evaluated:.1f}%")
    print(f"   Output directory:            {output.resolve()}")
    print("=" * 60)


def main():
    ap = argparse.ArgumentParser(
        description="Extract visually diverse (decorrelated) frames from a video."
    )
    ap.add_argument("--video",      required=True, help="Path to input video")
    ap.add_argument("--output",     default="./diverse_frames", help="Output folder")
    ap.add_argument("--min-stride", type=int, default=0,
                    help="Minimum frames to skip between candidates. 0 = auto (fps/3)")
    ap.add_argument("--similarity", type=float, default=0.88,
                    help="Cosine-similarity ceiling. Lower = more diverse / fewer frames")
    ap.add_argument("--max-frames", type=int, default=500,
                    help="Stop after saving this many frames")
    ap.add_argument("--no-quality-filter", action="store_true",
                    help="Disable the dark/blurry frame rejection")
    args = ap.parse_args()

    extract(
        video_path=args.video,
        output_dir=args.output,
        min_stride=args.min_stride,
        similarity=args.similarity,
        max_frames=args.max_frames,
        quality_filter=not args.no_quality_filter
    )


if __name__ == "__main__":
    main()
