import json
import numpy as np
import h5py
from pathlib import Path
from tqdm import tqdm
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
from matplotlib.patches import Polygon
from scipy.optimize import linear_sum_assignment
from skimage.measure import find_contours
from skimage.transform import resize

def batched_iou(x, y=None):
    """IoU between (B, H, W)"""
    if y is None:
        y = x

    xp = x[:, None]
    yp = y[None]

    intersection = (xp & yp).sum(axis=(-1, -2))
    union = (xp | yp).sum(axis=(-1, -2))

    return intersection / union



def evaluate_directory(input_dir, dataset_path, output_dir=None):
    """
    Evaluate all predictions in a directory against ground truth.

    Arguments:
        input_dir (str): Directory containing prediction files (e.g., .npy or .h5 files)
        dataset_path (str): Path to spelke_bench.h5 dataset file
        output_dir (str, optional): Directory to save results. If None, results are only returned.

    Returns:
        dict: Dictionary containing:
            - 'mean_AP': Mean Average Precision across all images
            - 'mean_AR': Mean Average Recall across all images
            - 'mean_iou': Mean IoU across all images
            - 'per_image_results': List of per-image results
            - 'summary': Summary statistics
    """

    input_dir = Path(input_dir)

    # Load ground truth dataset
    print(f"Loading ground truth from {dataset_path}")
    gt_dataset = h5py.File(dataset_path, 'r')

    # Find all prediction files
    pred_files = sorted(list(input_dir.glob('*.npy')) + list(input_dir.glob('*.npz')))

    if len(pred_files) == 0:
        # Try .h5 format
        pred_files = sorted(list(input_dir.glob('*.h5')))

    print(f"Found {len(pred_files)} prediction files")

    all_results = []
    aps = []
    ars = []
    mean_ious = []

    for pred_file in tqdm(pred_files, desc="Evaluating predictions"):
        # Extract image name from filename
        img_name = pred_file.stem

        # Check if this image exists in ground truth
        if img_name not in gt_dataset:
            print(f"Warning: {img_name} not found in ground truth dataset, skipping")
            continue

        # Load ground truth segments
        gt_segments = gt_dataset[img_name]['segment'][:]  # Shape: (M, H, W)

        # Load predicted segments
        with h5py.File(pred_file, 'r') as f:
            pred_segments = f['segment_pred'][:]

        # Ensure proper shape
        if pred_segments.ndim == 2:
            pred_segments = pred_segments[np.newaxis, ...]

        # Evaluate this image
        result = evaluate_AP_AR_single_image(pred_segments, gt_segments)

        # Calculate mean IoU for matched pairs
        iou_mat = result['iou_mat']
        gt_inds, pred_inds = result['assignments']
        matched_ious = iou_mat[gt_inds, pred_inds]
        mean_iou = np.mean(matched_ious) if len(matched_ious) > 0 else 0.0

        result['image_name'] = img_name
        result['mean_iou'] = mean_iou
        result['num_gt'] = gt_segments.shape[0]
        result['num_pred'] = pred_segments.shape[0]

        all_results.append(result)
        aps.append(result['AP'])
        ars.append(result['AR'])
        mean_ious.append(mean_iou)

    gt_dataset.close()

    # Compute aggregate statistics
    summary = {
        'mean_AP': np.mean(aps) if aps else 0.0,
        'std_AP': np.std(aps) if aps else 0.0,
        'mean_AR': np.mean(ars) if ars else 0.0,
        'std_AR': np.std(ars) if ars else 0.0,
        'mean_iou': np.mean(mean_ious) if mean_ious else 0.0,
        'std_iou': np.std(mean_ious) if mean_ious else 0.0,
        'num_images': len(all_results)
    }

    print("EVALUATION RESULTS")
    print(f"Number of images: {summary['num_images']}")
    print(f"Mean AP: {summary['mean_AP']:.4f} ± {summary['std_AP']:.4f}")
    print(f"Mean AR: {summary['mean_AR']:.4f} ± {summary['std_AR']:.4f}")
    print(f"Mean IoU: {summary['mean_iou']:.4f} ± {summary['std_iou']:.4f}")

    results_dict = {
        'mean_AP': summary['mean_AP'],
        'mean_AR': summary['mean_AR'],
        'mean_iou': summary['mean_iou'],
        'per_image_results': all_results,
        'summary': summary
    }

    # Save results if output directory specified
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save summary as JSON if it doesn't already exist
        summary_file = output_dir / 'summary.json'
        if not summary_file.exists():
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2)
        else:
            print(f"Summary JSON already exists at {summary_file}, skipping creation.")

    return results_dict

def evaluate_AP_AR_single_image(pred_segments, gt_segments):
    """
    Compute Average Precision (AP) and Average Recall (AR) for a single image.
    Precision and Recall are computed over IoU=.50:.05:.95.

    The procedure is as follows:
      1. Assign predicted segments to one of the gt segments, such that
        the IoU between gt and pred in each bin is maximized (globally).
      2. Compute True Positives, i.e. number of bins such that
        the IoU between gt and pred is greater than IoU threshold.
      3. Compute Precision and Recall, average across IoU thresholds.

    Arguments:
      pred_segments (N, H, W): N predicted segment masks.
      gt_segments (M, H, W): M ground truth segment masks.

    Returns:
      (dict(str: any)): A dictionary containing evaluation results.
    """

    iou_mat = batched_iou(gt_segments, pred_segments)
    gt_inds, pred_inds = linear_sum_assignment(1. - iou_mat)

    ious = iou_mat[gt_inds, pred_inds]

    num_gt_segments = gt_segments.shape[0]
    num_pred_segments = pred_segments.shape[0]

    precisions = []
    recalls = []

    thresholds = np.arange(start=0.50, stop=0.95, step=0.05)

    for i, iou_thresh in enumerate(thresholds):
        tp = np.count_nonzero(ious >= iou_thresh)

        if num_pred_segments == 0:
            precisions.append(0)
        else:
            precisions.append(tp / num_pred_segments)

        if num_gt_segments == 0:
            recalls.append(0)
        else:
            recalls.append(tp / num_gt_segments)

    return {
        'AP': np.mean(precisions),
        'AR': np.mean(recalls),
        'assignments': [gt_inds, pred_inds],
        'iou_mat': iou_mat,
        'thresholds': thresholds
    }

def plot_segment_overlay(ax, img, segment_mask, poke_xy=None, overlay_alpha=0.7):
    """
    Overlay a binary segment mask on an image with yellow transparent overlay, borders, and optional poke point.

    Args:
        ax: Matplotlib axis to plot on
        img: (H, W, 3) RGB image
        segment_mask: (H_seg, W_seg) binary mask, can be smaller than image
        poke_xy: Optional (x, y) tuple for poke point (in image coordinates)
        overlay_alpha: Alpha for the yellow overlay
    """

    # Resize mask to match image shape
    resized_mask = resize(segment_mask, (img.shape[0], img.shape[1]), order=0, preserve_range=True).astype(bool)

    # Create transparent-yellow colormap
    yellow_cmap = ListedColormap([[1, 1, 0, 0], [1, 1, 0, 1.0]])

    # Show image and overlay
    ax.imshow(img)
    ax.imshow(resized_mask, cmap=yellow_cmap, alpha=overlay_alpha)

    # Draw black border
    contours = find_contours(resized_mask.astype(float), 0.5)
    for contour in contours:
        polygon = Polygon(contour[:, [1, 0]], closed=True, edgecolor='black', facecolor='none', linewidth=2)
        ax.add_patch(polygon)

    # Draw poke point as red circle with black edge
    if poke_xy is not None:
        x, y = poke_xy
        poke_circle = Circle(
            (x, y), radius=4, facecolor='red',
            edgecolor='black', linewidth=2, zorder=10
        )
        ax.add_patch(poke_circle)

    ax.axis('off')
    # ax.set_title("Segment Overlay")
    return ax

import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment
from matplotlib.patches import Circle


def visualize_results(input_dir, dataset_path, output_dir):
    """
    Create visualizations for each prediction file showing:
    - Top row: GT segments with centroids (one per GT segment)
    - Bottom row: Matched predicted segments (one per matched prediction)
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    vis_dir = output_dir / 'visualizations'
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Load ground truth dataset
    gt_dataset = h5py.File(dataset_path, 'r')

    # Find all prediction files
    pred_files = sorted(list(input_dir.glob('*.h5')))

    print(f"Creating visualizations for {len(pred_files)} images...")

    for pred_file in tqdm(pred_files, desc="Visualizing"):
        img_name = pred_file.stem

        if img_name not in gt_dataset:
            continue

        # Load data
        gt_rgb = gt_dataset[img_name]['rgb'][:]
        gt_segments = gt_dataset[img_name]['segment'][:]
        gt_centroids = gt_dataset[img_name]['centroid'][:]

        with h5py.File(pred_file, 'r') as f:
            pred_segments = f['segments'][:]

        # Ensure pred_segments has correct shape
        if pred_segments.ndim == 2:
            pred_segments = pred_segments[np.newaxis, ...]

        # Compute IoU and find best matches
        iou_mat = batched_iou(gt_segments, pred_segments)
        gt_inds, pred_inds = linear_sum_assignment(1. - iou_mat)

        num_gt = len(gt_segments)

        if num_gt == 0:
            continue

        # Create 2-row visualization
        fig, axes = plt.subplots(2, num_gt, figsize=(4 * num_gt, 8))

        # Handle case with single GT segment
        if num_gt == 1:
            axes = axes.reshape(2, 1)

        # Generate colors for different segments
        colors = plt.cm.tab10(np.linspace(0, 1, num_gt))

        # Top row: GT segments with centroids
        for i in range(num_gt):
            ax = axes[0, i]
            ax.imshow(gt_rgb)

            # Overlay GT segment
            gt_overlay = np.zeros((*gt_segments[i].shape, 4))
            gt_overlay[gt_segments[i] > 0] = [*colors[i][:3], 0.6]  # Colored overlay
            ax.imshow(gt_overlay)

            # Draw centroid
            centroid = gt_centroids[i]
            circle = Circle((centroid[0], centroid[1]), radius=5,
                            color='yellow', fill=True, linewidth=2,
                            edgecolor='white', zorder=10)
            ax.add_patch(circle)

            ax.set_title(f'GT Segment {i}', fontsize=10, fontweight='bold')
            ax.axis('off')

        # Bottom row: Matched predicted segments
        for idx, (gt_idx, pred_idx) in enumerate(zip(gt_inds, pred_inds)):
            if idx >= num_gt:
                break

            ax = axes[1, idx]
            ax.imshow(gt_rgb)

            # Overlay predicted segment with same color as corresponding GT
            pred_overlay = np.zeros((*pred_segments[pred_idx].shape, 4))
            pred_overlay[pred_segments[pred_idx] > 0] = [*colors[gt_idx][:3], 0.6]
            ax.imshow(pred_overlay)

            # Draw centroid (from GT for reference)
            centroid = gt_centroids[gt_idx]
            circle = Circle((centroid[0], centroid[1]), radius=5,
                            color='yellow', fill=True, linewidth=2,
                            edgecolor='white', zorder=10)
            ax.add_patch(circle)

            iou = iou_mat[gt_idx, pred_idx]
            ax.set_title(f'Pred Segment {pred_idx}\nIoU: {iou:.3f}',
                         fontsize=10, fontweight='bold')
            ax.axis('off')

        # Handle unmatched GT segments (fill bottom row with empty plots)
        for i in range(len(gt_inds), num_gt):
            ax = axes[1, i]
            ax.imshow(gt_rgb)
            ax.set_title('No Match', fontsize=10, fontweight='bold', color='red')
            ax.axis('off')

        plt.suptitle(f'{img_name}', fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()

        # Save figure
        save_path = vis_dir / f'{img_name}_comparison.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    gt_dataset.close()
    print(f"\nVisualizations saved to {vis_dir}")
