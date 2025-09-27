# Project Overview: Train Wrinkle Net

## Project Description

This project focuses on developing an AI model capable of recognizing facial wrinkles and performing wrinkle segmentation. The model will be trained using the FFHQ-detect-face-wrinkles dataset and will leverage the Unet architecture for segmentation tasks. The ultimate goal is to create a lightweight AI model suitable for real-time applications, such as live streaming via a webcam.

## Key Features

- **Wrinkle Recognition and Segmentation**: The AI model will identify and segment facial wrinkles with high accuracy.
- **Lightweight Design**: The model will be optimized to ensure it is lightweight and efficient for real-time use.
- **ONNX Format**: The trained model will be exported to ONNX format for compatibility and deployment flexibility.
- **Integration with OpenCV**: OpenCV will be used for image processing tasks.
- **Mediapipe Face Mesh Integration**: The model will work in conjunction with the Mediapipe Face Mesh model to enhance facial analysis capabilities.

## Plan: Lightweight Wrinkle Segmentation for SegmeCam (256×256)

### Goals

- Achieve a natural "anti-wrinkle" effect without a plastic look.

- Maintain high FPS even with two existing models running simultaneously.

- Operate only on face-ROI (aligned 256×256).

## Dataset

**Note**: We will not use the entire dataset from [FFHQ-detect-face-wrinkles](https://github.com/rmsandu/FFHQ-detect-face-wrinkles/blob/main/utils/download_ffhq.py) due to its large size. Instead, we will select a smaller subset that fits within storage constraints. The FFHQ-Wrinkle dataset includes:

- **manual-wrinkle-masks** (1,000 PNG): ~2.8 MB
- **weak-wrinkle-masks** (50,000 PNG): ~6.94 GB
- **face-parsed-labels** (1,000 npy): ~5.1 MB

The total size of the dataset on Google Drive is approximately 6.95 GB.

- The training dataset will be a carefully selected subset of the FFHQ-detect-face-wrinkles repository. This subset will include aligned 256×256 face crops and corresponding wrinkle masks to ensure compatibility with the model architecture while minimizing storage requirements.

Dataset source: [FFHQ-detect-face-wrinkles](https://github.com/rmsandu/FFHQ-detect-face-wrinkles/blob/main/utils/download_ffhq.py)

### Dataset (Small and Efficient)

- Aligned 256×256 face crops (warped using 3–5 FaceMesh points).

- Initial dataset: 800–1500 ROIs with masks (binary 0/255). Minimum viable: 200–500 samples.

- Augmentation techniques: lighting/gamma adjustments, JPEG compression, motion blur, color jitter.

- Alternative: Pretrain on weak labels (10–50k samples) → Fine-tune on ~1k manually labeled samples.

### Model & Training

- **Architecture**: UNet-tiny (base=16–32, ~0.5–1.5M parameters).

- **Input**: 256×256 resolution.

- **Loss Function**: Binary Cross-Entropy (BCE) + Dice (or Tversky with α=0.3, β=0.7).

- **Optimizer**: AdamW with learning rate 1e-3.

- **Epochs**: 30–50 with EarlyStopping (patience 5–8).

- **Training Enhancements**: Mixed precision (AMP), batch size 8–16, dataloader with pin_memory and num_workers.

- **Export**: ONNX (dynamic H/W). Quantize to FP16/INT8 post-export.

### Runtime Integration (C++)

1. **Face Detection**: Use FaceMesh to locate the face and create an affine transform to align to 256×256.

2. **Segmentation**: Run the segmentation model on the aligned ROI to produce a 1-channel soft mask [0..1].

3. **Warp Back**: Transform the mask back to the original space (invert affine transform).

4. **Post-Processing**:

   - Thin and dilate the mask by 1 pixel.

   - Apply a small Gaussian blur (σ≈1.2).

   - Inpaint only along the narrow mask (Telea r=2–3).

   - Float-blend: `dst = dst + gain * a * (res − dst)`, convert to 8-bit at the end.

### Scheduler (Maintain FPS)

- Perform segmentation every N frames (N=5–10), warp/EMA between frames.

- Gate activation based on expression (blendshape): Trigger on smile/cheek > threshold.

- Adaptive budget: Adjust stride/input size based on frame time.

### Performance Expectations (3080 Ti / CPU)

- **UNet-tiny @256 FP16**: ≪1 ms/inference on 3080 Ti (overkill).

- **CPU @256**: Typically 2–5 ms/ROI. Amortized ≪1 ms with stride + warp/EMA.

- Common bottleneck: Copy/resize/inpaint → Keep the mask narrow and preallocate buffers.

### Baseline Without New Model (Fallback)

- Use Difference of Gaussian (DoG) or Laplacian of Gaussian (LoG) on Y-channel → Threshold → Thin → Dilate 1–2 px.

- Inpaint (Telea r=2–3) + soft-blend. Lightweight, fast, and often "good enough."

### Quick Runbook

1. Prepare a 256×256 aligned ROI dataset (images/ + masks/).

2. Train UNet-tiny (AMP, EarlyStopping).

3. Export ONNX (+ optionally simplify with onnxsim, quantize to FP16/INT8).

4. Integrate into SegmeCam: ROI align → segmentation (every 5–10 frames) → warp → inpaint/float-blend.

### Production-Ready Checklist

- Add `ENSURE_SAME` guards before math operations; blend in `CV_32F`; ensure mask is 1-channel → 3-channel.

- Use `cv::Mat::create()` for scratch buffers; avoid heap allocations in the hot path.

- Unit tests: Run 100 frames with random scale/pose to ensure no arithmetic operation errors.

## Technologies Used

- **Unet Architecture**: For wrinkle segmentation tasks.

- **ONNX**: For exporting the trained model.

- **OpenCV**: For real-time image processing.

- **Mediapipe Face Mesh**: For enhanced facial analysis.

## Applications

- **Beauty and skincare analysis**

- **Health monitoring**

- **Augmented reality applications**

## Future Work

- Further optimization of the model for mobile and edge devices.

- Expanding the dataset to include diverse facial features and conditions.

- Integration with other Mediapipe models for comprehensive facial analysis.
