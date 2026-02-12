"""
DNN Assignment 3 - Part B: Object Detection - YOLO vs RT-DETR
Uses Ultralytics library for both YOLOv8 and RT-DETR.
Dataset: COCO val2017 (subset of 200 images).

Produces:
  - mAP@0.5 and mAP@0.75 for both models
  - Per-class AP comparison
  - Inference speed (FPS) comparison
  - Model size comparison
  - Failure analysis with categorization (small/medium/large, occlusion, crowded)
  - Confidence distribution analysis
  - Annotated failure images side-by-side
"""

import os
import json
import zipfile
import numpy as np
from collections import defaultdict
import time

import torch
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from ultralytics import YOLO
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RESULTS_DIR = "results/part_b"
NUM_IMAGES = 200  # number of images to evaluate
CONF_THRESHOLD = 0.25
os.makedirs(RESULTS_DIR, exist_ok=True)

# We evaluate on COCO classes that the models were trained on
# Both YOLOv8 and RT-DETR are trained on the 80 COCO classes


# ---------------------------------------------------------------------------
# Dataset - COCO val2017
# ---------------------------------------------------------------------------

def download_file(url, dest_path):
    """Download a file with progress reporting."""
    print(f"  Downloading {url.split('/')[-1]}...")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get('content-length', 0))
    downloaded = 0
    with open(dest_path, 'wb') as f:
        for chunk in resp.iter_content(chunk_size=8192 * 16):
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100
                print(f"\r    {pct:.1f}% ({downloaded // (1024*1024)}MB / {total // (1024*1024)}MB)", end="", flush=True)
    print()


def load_coco_data():
    """Download and load COCO val2017 images and annotations."""
    data_dir = './data/coco'
    img_dir = os.path.join(data_dir, 'val2017')
    ann_file = os.path.join(data_dir, 'annotations', 'instances_val2017.json')

    os.makedirs(data_dir, exist_ok=True)

    # Download images if needed
    if not os.path.isdir(img_dir):
        img_zip = os.path.join(data_dir, 'val2017.zip')
        if not os.path.exists(img_zip):
            download_file("http://images.cocodataset.org/zips/val2017.zip", img_zip)
        print("  Extracting images...")
        with zipfile.ZipFile(img_zip, 'r') as z:
            z.extractall(data_dir)
        print("  Done.")

    # Download annotations if needed
    ann_dir = os.path.join(data_dir, 'annotations')
    if not os.path.exists(ann_file):
        ann_zip = os.path.join(data_dir, 'annotations.zip')
        if not os.path.exists(ann_zip):
            download_file("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", ann_zip)
        print("  Extracting annotations...")
        with zipfile.ZipFile(ann_zip, 'r') as z:
            z.extractall(data_dir)
        print("  Done.")

    # Load annotations
    print("  Loading COCO annotations...")
    with open(ann_file, 'r') as f:
        coco = json.load(f)

    # Build category ID -> name mapping
    cat_id_to_name = {cat['id']: cat['name'] for cat in coco['categories']}

    # Build image ID -> annotations mapping
    img_id_to_anns = defaultdict(list)
    for ann in coco['annotations']:
        if ann.get('iscrowd', 0):
            continue
        img_id_to_anns[ann['image_id']].append(ann)

    # Build image ID -> file info mapping
    img_id_to_info = {img['id']: img for img in coco['images']}

    return img_dir, img_id_to_anns, img_id_to_info, cat_id_to_name, coco


def load_images_and_gt(img_dir, img_id_to_anns, img_id_to_info, cat_id_to_name, num_images):
    """Load a subset of images and their ground truth boxes."""
    # Get image IDs that have annotations, sorted for reproducibility
    valid_ids = sorted([img_id for img_id in img_id_to_anns if len(img_id_to_anns[img_id]) > 0])

    # Evenly space for diversity
    step = max(1, len(valid_ids) // num_images)
    selected_ids = valid_ids[::step][:num_images]

    images = []
    gt_boxes_list = []
    img_ids = []

    print(f"  Loading {len(selected_ids)} images...")
    for img_id in selected_ids:
        info = img_id_to_info[img_id]
        img_path = os.path.join(img_dir, info['file_name'])
        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path).convert('RGB')
        images.append(img)
        img_ids.append(img_id)

        # Parse annotations: (class_name, [x1,y1,x2,y2], iscrowd)
        gt_boxes = []
        for ann in img_id_to_anns[img_id]:
            cat_name = cat_id_to_name[ann['category_id']]
            x, y, w, h = ann['bbox']  # COCO format: [x, y, width, height]
            box = [x, y, x + w, y + h]
            iscrowd = ann.get('iscrowd', 0)
            gt_boxes.append((cat_name, box, iscrowd))
        gt_boxes_list.append(gt_boxes)

    return images, gt_boxes_list, img_ids


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0


def compute_ap(precisions, recalls):
    """Average Precision with all-point interpolation (VOC2010+ style)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return ap


def compute_map(all_detections, all_gt_boxes, class_names, iou_threshold=0.5):
    """Compute mAP at a given IoU threshold."""
    class_dets = defaultdict(list)
    class_gts = defaultdict(list)
    class_ngt = defaultdict(int)

    for img_idx, gts in enumerate(all_gt_boxes):
        for cls_name, box, iscrowd in gts:
            class_gts[cls_name].append((img_idx, box, iscrowd))
            if not iscrowd:
                class_ngt[cls_name] += 1

    for img_idx, dets in enumerate(all_detections):
        for cls_name, conf, box in dets:
            class_dets[cls_name].append((img_idx, conf, box))

    aps = {}
    for cls_name in class_names:
        if class_ngt[cls_name] == 0:
            continue

        dets = sorted(class_dets[cls_name], key=lambda x: x[1], reverse=True)

        gt_by_img = defaultdict(list)
        for idx, (img_idx, box, iscrowd) in enumerate(class_gts[cls_name]):
            gt_by_img[img_idx].append((idx, box, iscrowd))

        gt_matched = {}
        tp, fp = [], []

        for img_idx, conf, det_box in dets:
            best_iou = 0
            best_gt_idx = -1
            best_iscrowd = False
            for gt_idx, gt_box, iscrowd in gt_by_img[img_idx]:
                iou = compute_iou(det_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
                    best_iscrowd = iscrowd

            if best_iou >= iou_threshold and best_gt_idx >= 0:
                if best_gt_idx not in gt_matched:
                    if not best_iscrowd:
                        tp.append(1); fp.append(0)
                    else:
                        tp.append(0); fp.append(0)
                    gt_matched[best_gt_idx] = True
                else:
                    tp.append(0); fp.append(1)
            else:
                tp.append(0); fp.append(1)

        if not tp:
            aps[cls_name] = 0.0
            continue

        tp_cum = np.cumsum(tp).astype(float)
        fp_cum = np.cumsum(fp).astype(float)
        recalls = tp_cum / class_ngt[cls_name]
        precisions = tp_cum / (tp_cum + fp_cum)
        aps[cls_name] = compute_ap(precisions, recalls)

    mAP = np.mean(list(aps.values())) if aps else 0.0
    return mAP, aps


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_model_on_images(model, images, model_name):
    """Run model and return detections + timing info."""
    all_detections = []
    total_time = 0.0
    print(f"  Running {model_name} on {len(images)} images...")

    for i, img in enumerate(images):
        start = time.time()
        results = model(img, conf=CONF_THRESHOLD, verbose=False)
        elapsed = time.time() - start
        total_time += elapsed

        dets = []
        for r in results:
            boxes = r.boxes
            for j in range(len(boxes)):
                cls_id = int(boxes.cls[j].item())
                conf = float(boxes.conf[j].item())
                xyxy = boxes.xyxy[j].cpu().numpy().tolist()
                cls_name = model.names[cls_id]
                dets.append((cls_name, conf, xyxy))
        all_detections.append(dets)

        if (i + 1) % 50 == 0:
            print(f"    Processed {i+1}/{len(images)} images")

    avg_fps = len(images) / total_time
    print(f"  {model_name} inference: {total_time:.1f}s total, {avg_fps:.1f} FPS")
    return all_detections, total_time, avg_fps


# ---------------------------------------------------------------------------
# Per-image scoring and failure analysis
# ---------------------------------------------------------------------------

def compute_per_image_score(detections, gt_boxes, iou_threshold=0.5):
    gt_valid = [(c, b) for c, b, d in gt_boxes if not d]
    if not gt_valid:
        return 1.0

    matched = 0
    used = set()
    for cls_name, box in gt_valid:
        best_iou = 0
        best_idx = -1
        for idx, (det_cls, det_conf, det_box) in enumerate(detections):
            if idx in used or det_cls != cls_name:
                continue
            iou = compute_iou(box, det_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_iou >= iou_threshold and best_idx >= 0:
            matched += 1
            used.add(best_idx)

    return matched / len(gt_valid)


def classify_object_size(box):
    """Classify object size as small/medium/large based on area (COCO definitions)."""
    w = box[2] - box[0]
    h = box[3] - box[1]
    area = w * h
    if area < 1024:       # ~32x32 (COCO "small")
        return "small"
    elif area < 9216:     # ~96x96 (COCO "medium")
        return "medium"
    else:
        return "large"


def check_occlusion(gt_boxes):
    """Check if objects overlap (proxy for occlusion)."""
    boxes = [b for _, b, d in gt_boxes if not d]
    occluded_count = 0
    for i, b1 in enumerate(boxes):
        for j, b2 in enumerate(boxes):
            if i >= j:
                continue
            iou = compute_iou(b1, b2)
            if iou > 0.05:
                occluded_count += 1
    return occluded_count


def analyze_failures(images, yolo_dets, rtdetr_dets, gt_boxes_list):
    """Find and categorize failure images."""
    yolo_scores = []
    rtdetr_scores = []

    for i in range(len(images)):
        ys = compute_per_image_score(yolo_dets[i], gt_boxes_list[i])
        rs = compute_per_image_score(rtdetr_dets[i], gt_boxes_list[i])
        yolo_scores.append(ys)
        rtdetr_scores.append(rs)

    yolo_fails = []
    rtdetr_fails = []
    for i in range(len(images)):
        diff = rtdetr_scores[i] - yolo_scores[i]
        if diff > 0.15:
            yolo_fails.append((i, yolo_scores[i], rtdetr_scores[i]))
        elif diff < -0.15:
            rtdetr_fails.append((i, yolo_scores[i], rtdetr_scores[i]))

    yolo_fails.sort(key=lambda x: x[2] - x[1], reverse=True)
    rtdetr_fails.sort(key=lambda x: x[1] - x[2], reverse=True)

    return yolo_fails[:10], rtdetr_fails[:10], yolo_scores, rtdetr_scores


def detailed_failure_analysis(gt_boxes_list, indices, model_name):
    """Categorize failures by object size, occlusion, and scene complexity."""
    stats = {
        "total_objects": 0,
        "size_distribution": {"small": 0, "medium": 0, "large": 0},
        "images_with_occlusion": 0,
        "avg_objects_per_image": 0,
        "crowded_images": 0,
        "class_counts": defaultdict(int),
        "aspect_ratios": [],
    }

    total_objects = 0
    for idx, ys, rs in indices:
        gts = [(c, b) for c, b, d in gt_boxes_list[idx] if not d]
        total_objects += len(gts)

        if len(gts) > 5:
            stats["crowded_images"] += 1

        occlusion = check_occlusion(gt_boxes_list[idx])
        if occlusion > 0:
            stats["images_with_occlusion"] += 1

        for cls_name, box in gts:
            size_cat = classify_object_size(box)
            stats["size_distribution"][size_cat] += 1
            stats["class_counts"][cls_name] += 1
            w = box[2] - box[0]
            h = box[3] - box[1]
            if h > 0:
                stats["aspect_ratios"].append(w / h)

    stats["total_objects"] = total_objects
    stats["avg_objects_per_image"] = total_objects / max(1, len(indices))

    print(f"\n--- {model_name} Failure Analysis ---")
    print(f"  Number of failure images: {len(indices)}")
    print(f"  Total GT objects in failure images: {stats['total_objects']}")
    print(f"  Avg objects per failure image: {stats['avg_objects_per_image']:.1f}")
    print(f"  Object size distribution:")
    for sz, cnt in stats["size_distribution"].items():
        pct = 100 * cnt / max(1, stats["total_objects"])
        print(f"    {sz:>8s}: {cnt} ({pct:.1f}%)")
    print(f"  Images with overlapping objects: {stats['images_with_occlusion']}")
    print(f"  Crowded images (>5 objects): {stats['crowded_images']}")
    print(f"  Classes involved: {dict(stats['class_counts'])}")
    if stats["aspect_ratios"]:
        ar = stats["aspect_ratios"]
        print(f"  Aspect ratio stats: min={min(ar):.2f}, max={max(ar):.2f}, "
              f"mean={np.mean(ar):.2f}, std={np.std(ar):.2f}")

    return stats


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def draw_detections(img, detections, gt_boxes, title):
    img_draw = img.copy()
    draw = ImageDraw.Draw(img_draw)
    for cls_name, box, diff in gt_boxes:
        color = "lime" if not diff else "yellow"
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0], max(0, box[1] - 12)), f"GT:{cls_name}", fill=color)
    for cls_name, conf, box in detections:
        draw.rectangle(box, outline="red", width=2)
        draw.text((box[0], max(0, box[1] - 12)), f"{cls_name}:{conf:.2f}", fill="red")
    return img_draw


def save_failure_images(images, detections, gt_boxes_list, indices,
                        model_name, other_model_dets):
    save_dir = os.path.join(RESULTS_DIR, f"{model_name}_failures")
    os.makedirs(save_dir, exist_ok=True)

    other_name = "RT-DETR" if model_name == "YOLOv8" else "YOLOv8"

    for rank, (idx, score_self, score_other) in enumerate(indices):
        img = images[idx]
        gt = gt_boxes_list[idx]

        sizes = [classify_object_size(b) for _, b, d in gt if not d]
        size_info = f"Objects: {len(sizes)} | S:{sizes.count('small')} M:{sizes.count('medium')} L:{sizes.count('large')}"

        fig, axes = plt.subplots(1, 2, figsize=(16, 8))

        img_model = draw_detections(img, detections[idx], gt, model_name)
        img_other = draw_detections(img, other_model_dets[idx], gt, other_name)

        axes[0].imshow(img_model)
        axes[0].set_title(f"{model_name} (recall: {score_self:.2f})", fontsize=12)
        axes[0].axis('off')

        axes[1].imshow(img_other)
        axes[1].set_title(f"{other_name} (recall: {score_other:.2f})", fontsize=12)
        axes[1].axis('off')

        plt.suptitle(f"Failure #{rank+1} (Image {idx})\n{size_info}\n"
                     f"Green=GT, Red=Detection", fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"failure_{rank+1}_img{idx}.png"), dpi=120)
        plt.close()

    print(f"  Saved {len(indices)} failure images to {save_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Part B: Object Detection - YOLO vs RT-DETR")
    print("=" * 60)

    # Download / load COCO val2017
    print("\nPreparing COCO val2017 dataset...")
    img_dir, img_id_to_anns, img_id_to_info, cat_id_to_name, coco = load_coco_data()
    images, gt_boxes_list, img_ids = load_images_and_gt(
        img_dir, img_id_to_anns, img_id_to_info, cat_id_to_name, NUM_IMAGES
    )

    # All class names present in our subset
    all_class_names = sorted(set(c for gts in gt_boxes_list for c, _, _ in gts))

    # Dataset statistics
    total_gt = sum(len([g for g in gts if not g[2]]) for gts in gt_boxes_list)
    all_sizes = []
    for gts in gt_boxes_list:
        for _, box, iscrowd in gts:
            if not iscrowd:
                all_sizes.append(classify_object_size(box))
    print(f"  Loaded {len(images)} images with {total_gt} GT objects")
    print(f"  Size distribution: S={all_sizes.count('small')} "
          f"M={all_sizes.count('medium')} L={all_sizes.count('large')}")
    print(f"  Classes present: {len(all_class_names)}")

    # Load models
    print("\nLoading pretrained models...")
    print("  Loading YOLOv8n...")
    yolo_model = YOLO("yolov8n.pt")
    print("  Loading RT-DETR-l...")
    rtdetr_model = YOLO("rtdetr-l.pt")

    # Model size comparison
    yolo_params = sum(p.numel() for p in yolo_model.model.parameters())
    rtdetr_params = sum(p.numel() for p in rtdetr_model.model.parameters())
    print(f"\n  YOLOv8n parameters: {yolo_params:,}")
    print(f"  RT-DETR-l parameters: {rtdetr_params:,}")
    print(f"  RT-DETR is {rtdetr_params/yolo_params:.1f}x larger than YOLOv8n")

    # Run inference
    print("\nRunning inference...")
    yolo_dets, yolo_time, yolo_fps = run_model_on_images(yolo_model, images, "YOLOv8")
    rtdetr_dets, rtdetr_time, rtdetr_fps = run_model_on_images(rtdetr_model, images, "RT-DETR")

    # Compute mAP at multiple thresholds
    print("\nComputing mAP...")
    yolo_map50, yolo_aps50 = compute_map(yolo_dets, gt_boxes_list, all_class_names, iou_threshold=0.5)
    rtdetr_map50, rtdetr_aps50 = compute_map(rtdetr_dets, gt_boxes_list, all_class_names, iou_threshold=0.5)
    yolo_map75, yolo_aps75 = compute_map(yolo_dets, gt_boxes_list, all_class_names, iou_threshold=0.75)
    rtdetr_map75, rtdetr_aps75 = compute_map(rtdetr_dets, gt_boxes_list, all_class_names, iou_threshold=0.75)

    # Summary table
    print(f"\n{'='*65}")
    print(f"{'Metric':<30s} {'YOLOv8n':>15s} {'RT-DETR-l':>15s}")
    print(f"{'-'*65}")
    print(f"{'Parameters':<30s} {yolo_params:>15,d} {rtdetr_params:>15,d}")
    print(f"{'Inference FPS':<30s} {yolo_fps:>15.1f} {rtdetr_fps:>15.1f}")
    print(f"{'Total inference time (s)':<30s} {yolo_time:>15.1f} {rtdetr_time:>15.1f}")
    print(f"{'mAP@0.5':<30s} {yolo_map50:>15.4f} {rtdetr_map50:>15.4f}")
    print(f"{'mAP@0.75':<30s} {yolo_map75:>15.4f} {rtdetr_map75:>15.4f}")
    print(f"{'-'*65}")

    # Per-class AP table (show top 20 classes by GT count)
    class_gt_counts = defaultdict(int)
    for gts in gt_boxes_list:
        for c, _, d in gts:
            if not d:
                class_gt_counts[c] += 1
    top_classes = sorted(class_gt_counts.keys(), key=lambda c: class_gt_counts[c], reverse=True)[:20]

    print(f"\n{'Class':<20s} {'#GT':>5s} {'YOLO AP@0.5':>12s} {'DETR AP@0.5':>12s} {'Diff':>8s}")
    print(f"{'-'*60}")
    for cls_name in top_classes:
        y_ap = yolo_aps50.get(cls_name, 0.0)
        r_ap = rtdetr_aps50.get(cls_name, 0.0)
        diff = r_ap - y_ap
        arrow = "+" if diff > 0 else ""
        print(f"  {cls_name:<18s} {class_gt_counts[cls_name]:>5d} {y_ap:>12.4f} {r_ap:>12.4f} {arrow}{diff:>7.4f}")
    print(f"{'='*60}")

    # Confidence distribution analysis
    print("\n--- Confidence Distribution ---")
    yolo_confs = [c for dets in yolo_dets for _, c, _ in dets]
    rtdetr_confs = [c for dets in rtdetr_dets for _, c, _ in dets]
    print(f"  YOLOv8 detections: {len(yolo_confs)} total")
    if yolo_confs:
        print(f"    Mean conf: {np.mean(yolo_confs):.3f}, Median: {np.median(yolo_confs):.3f}")
    print(f"  RT-DETR detections: {len(rtdetr_confs)} total")
    if rtdetr_confs:
        print(f"    Mean conf: {np.mean(rtdetr_confs):.3f}, Median: {np.median(rtdetr_confs):.3f}")

    # Failure analysis
    print("\nAnalyzing failure cases...")
    yolo_fails, rtdetr_fails, yolo_scores, rtdetr_scores = analyze_failures(
        images, yolo_dets, rtdetr_dets, gt_boxes_list
    )

    print(f"\nFound {len(yolo_fails)} images where YOLOv8 fails but RT-DETR succeeds")
    print(f"Found {len(rtdetr_fails)} images where RT-DETR fails but YOLOv8 succeeds")

    if yolo_fails:
        yolo_stats = detailed_failure_analysis(gt_boxes_list, yolo_fails, "YOLOv8")
    if rtdetr_fails:
        rtdetr_stats = detailed_failure_analysis(gt_boxes_list, rtdetr_fails, "RT-DETR")

    # Save failure images
    print("\nSaving annotated failure images...")
    if yolo_fails:
        save_failure_images(images, yolo_dets, gt_boxes_list,
                            yolo_fails, "YOLOv8", rtdetr_dets)
    if rtdetr_fails:
        save_failure_images(images, rtdetr_dets, gt_boxes_list,
                            rtdetr_fails, "RT-DETR", yolo_dets)

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------

    # Plot 1: mAP comparison + speed trade-off
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    metrics = ["mAP@0.5", "mAP@0.75"]
    yolo_vals = [yolo_map50, yolo_map75]
    rtdetr_vals = [rtdetr_map50, rtdetr_map75]

    x = np.arange(len(metrics))
    axes[0].bar(x - 0.2, yolo_vals, 0.4, label="YOLOv8n", color='#2196F3', alpha=0.8)
    axes[0].bar(x + 0.2, rtdetr_vals, 0.4, label="RT-DETR-l", color='#FF9800', alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].set_ylabel("mAP")
    axes[0].set_title("Mean Average Precision Comparison")
    axes[0].legend()
    for i, (yv, rv) in enumerate(zip(yolo_vals, rtdetr_vals)):
        axes[0].text(i - 0.2, yv + 0.01, f"{yv:.3f}", ha='center', fontsize=8)
        axes[0].text(i + 0.2, rv + 0.01, f"{rv:.3f}", ha='center', fontsize=8)

    axes[1].scatter(yolo_fps, yolo_map50, s=200, c='#2196F3', label="YOLOv8n",
                    edgecolors='black', zorder=5)
    axes[1].scatter(rtdetr_fps, rtdetr_map50, s=200, c='#FF9800', label="RT-DETR-l",
                    edgecolors='black', zorder=5)
    axes[1].set_xlabel("FPS (Inference Speed)")
    axes[1].set_ylabel("mAP@0.5")
    axes[1].set_title("Speed vs Accuracy Trade-off")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].annotate(f"YOLOv8n\n{yolo_fps:.0f} FPS",
                     (yolo_fps, yolo_map50), textcoords="offset points",
                     xytext=(10, -15), fontsize=8)
    axes[1].annotate(f"RT-DETR-l\n{rtdetr_fps:.0f} FPS",
                     (rtdetr_fps, rtdetr_map50), textcoords="offset points",
                     xytext=(10, 10), fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "map_and_speed.png"), dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/map_and_speed.png")

    # Plot 2: Per-class AP comparison (top 20 classes)
    if top_classes:
        fig, ax = plt.subplots(figsize=(14, 6))
        x_pos = np.arange(len(top_classes))
        y_vals = [yolo_aps50.get(c, 0) for c in top_classes]
        r_vals = [rtdetr_aps50.get(c, 0) for c in top_classes]
        ax.bar(x_pos - 0.2, y_vals, 0.4, label="YOLOv8n", alpha=0.8, color='#2196F3')
        ax.bar(x_pos + 0.2, r_vals, 0.4, label="RT-DETR-l", alpha=0.8, color='#FF9800')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(top_classes, rotation=45, ha='right')
        ax.set_ylabel("AP@0.5")
        ax.set_title("Per-Class Average Precision: YOLOv8n vs RT-DETR-l (Top 20 classes)")
        ax.legend()
        ax.grid(True, alpha=0.2, axis='y')
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "per_class_ap.png"), dpi=150)
        plt.close()
        print(f"Saved: {RESULTS_DIR}/per_class_ap.png")

    # Plot 3: Per-image score scatter
    plt.figure(figsize=(10, 8))
    plt.scatter(yolo_scores, rtdetr_scores, alpha=0.5, s=30, edgecolors='black', linewidths=0.3)
    plt.plot([0, 1], [0, 1], 'r--', alpha=0.5, label="Equal performance")
    plt.xlabel("YOLOv8 Per-Image Recall")
    plt.ylabel("RT-DETR Per-Image Recall")
    plt.title("Per-Image Detection Score: YOLOv8 vs RT-DETR")
    plt.legend()
    plt.grid(True, alpha=0.3)

    above = sum(1 for y, r in zip(yolo_scores, rtdetr_scores) if r > y + 0.05)
    below = sum(1 for y, r in zip(yolo_scores, rtdetr_scores) if y > r + 0.05)
    plt.text(0.05, 0.95, f"RT-DETR better: {above} images", transform=plt.gca().transAxes,
             fontsize=9, verticalalignment='top')
    plt.text(0.05, 0.90, f"YOLOv8 better: {below} images", transform=plt.gca().transAxes,
             fontsize=9, verticalalignment='top')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "per_image_scatter.png"), dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/per_image_scatter.png")

    # Plot 4: Confidence distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if yolo_confs:
        axes[0].hist(yolo_confs, bins=50, alpha=0.7, color='#2196F3', edgecolor='black', linewidth=0.5)
        axes[0].set_title(f"YOLOv8n Confidence Distribution (n={len(yolo_confs)})")
        axes[0].set_xlabel("Confidence")
        axes[0].set_ylabel("Count")
        axes[0].axvline(np.mean(yolo_confs), color='red', linestyle='--',
                        label=f"Mean: {np.mean(yolo_confs):.3f}")
        axes[0].legend()

    if rtdetr_confs:
        axes[1].hist(rtdetr_confs, bins=50, alpha=0.7, color='#FF9800', edgecolor='black', linewidth=0.5)
        axes[1].set_title(f"RT-DETR-l Confidence Distribution (n={len(rtdetr_confs)})")
        axes[1].set_xlabel("Confidence")
        axes[1].set_ylabel("Count")
        axes[1].axvline(np.mean(rtdetr_confs), color='red', linestyle='--',
                        label=f"Mean: {np.mean(rtdetr_confs):.3f}")
        axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confidence_distributions.png"), dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/confidence_distributions.png")

    # Plot 5: Model comparison summary
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    models = ["YOLOv8n", "RT-DETR-l"]
    colors_bar = ['#2196F3', '#FF9800']

    axes[0].bar(models, [yolo_params / 1e6, rtdetr_params / 1e6], color=colors_bar, alpha=0.8)
    axes[0].set_ylabel("Parameters (M)")
    axes[0].set_title("Model Size")
    for i, v in enumerate([yolo_params / 1e6, rtdetr_params / 1e6]):
        axes[0].text(i, v + 0.5, f"{v:.1f}M", ha='center', fontweight='bold')

    axes[1].bar(models, [yolo_fps, rtdetr_fps], color=colors_bar, alpha=0.8)
    axes[1].set_ylabel("FPS")
    axes[1].set_title("Inference Speed")
    for i, v in enumerate([yolo_fps, rtdetr_fps]):
        axes[1].text(i, v + 0.5, f"{v:.1f}", ha='center', fontweight='bold')

    axes[2].bar(models, [yolo_map50, rtdetr_map50], color=colors_bar, alpha=0.8)
    axes[2].set_ylabel("mAP@0.5")
    axes[2].set_title("Detection Accuracy")
    for i, v in enumerate([yolo_map50, rtdetr_map50]):
        axes[2].text(i, v + 0.005, f"{v:.3f}", ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison_summary.png"), dpi=150)
    plt.close()
    print(f"Saved: {RESULTS_DIR}/model_comparison_summary.png")

    print(f"\nDone! All Part B results saved to '{RESULTS_DIR}/'")
