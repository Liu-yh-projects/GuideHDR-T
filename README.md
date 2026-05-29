# GuideHDR-T

Official PyTorch implementation of **GuideHDR-T: Guided HDR Transformer with Motion Suppression and Implicit Cross-Exposure Calibration**.

GuideHDR-T reconstructs a high dynamic range (HDR) image from three low dynamic range (LDR) images with different exposures. The released code contains the model, data preprocessing, training, and testing scripts used in the paper.

## Network

The model is organized as a three-stage framework:

- **MPM**: Motion-aware Pre-Modulation Module for suppressing unreliable motion responses.
- **CESC**: Cross-Exposure Structure Calibration Module with phase-guided structure injection.
- **DAFN**: Dual-Attention Fusion Network for progressive feature fusion and HDR reconstruction.

## Folder Structure

```text
.
|-- dataset/
|   |-- dataset_sig17.py          # Kalantari/Tel data loading
|   `-- gen_crop_data.py          # crop training patches
|-- loss/
|   `-- loss.py                   # reconstruction, perceptual, SSIM, and FFT losses
|-- models/
|   |-- guidehdr_t.py             # GuideHDR-T network
|   `-- cgsf.py                   # CGSF block used in DAFN
|-- pretrain_model/               # put pretrained checkpoints here
|-- utils/
|   |-- checkpoint.py             # compatible checkpoint loading
|   `-- utils.py                  # HDR I/O, metrics, and color conversion
|-- train.py
|-- test.py
`-- requirements.txt
```

## Dependencies

```bash
conda create -n guidehdrt python=3.10 -y
conda activate guidehdrt
pip install -r requirements.txt
```

If `.hdr` reading fails with ImageIO, install the FreeImage plugin once:

```bash
python -c "import imageio; imageio.plugins.freeimage.download()"
```

## Datasets

The Kalantari and Tel datasets use the same data organization. Each scene should contain three `.tif` LDR images, `exposure.txt`, and the HDR ground truth.

```text
data/
|-- Kalantari17_dataset/
|   |-- Training/
|   |-- Test/
|   `-- sig17_training_crop128_stride64/
`-- Tel_dataset/
    |-- Training/
    |-- Test/
    `-- tel_training_crop128_stride64/
```

Generate cropped training patches:

```bash
python dataset/gen_crop_data.py \
  --data_root data/Kalantari17_dataset \
  --patch_size 128 \
  --stride 64 \
  --output_dir data/Kalantari17_dataset/sig17_training_crop128_stride64
```

For the Tel dataset, keep the same format and change `--data_root` and `--output_dir` accordingly.

## Train

Train on the Kalantari dataset:

```bash
python train.py \
  --dataset_dir data/Kalantari17_dataset \
  --sub_set sig17_training_crop128_stride64 \
  --logdir experiments/guidehdr_t_kalantari
```

Train on the Tel dataset:

```bash
python train.py \
  --dataset_dir data/Tel_dataset \
  --sub_set tel_training_crop128_stride64 \
  --logdir experiments/guidehdr_t_tel
```

## Test

Put the pretrained model in `pretrain_model/guidehdr_t.pth`, or pass the checkpoint path explicitly.

Test on the Kalantari dataset:

```bash
python test.py \
  --dataset_dir data/Kalantari17_dataset/Test \
  --pretrained_model pretrain_model/guidehdr_t.pth \
  --save_dir results/guidehdr_t_kalantari
```

Test on the Tel dataset:

```bash
python test.py \
  --dataset_dir data/Tel_dataset/Test \
  --pretrained_model pretrain_model/guidehdr_t.pth \
  --save_dir results/guidehdr_t_tel
```

The loader in `utils/checkpoint.py` supports both the public GuideHDR-T module names and earlier experimental checkpoint names.

## Results

Testing saves tone-mapped PNG results, HDR predictions, and ground-truth PNG images to `--save_dir`. The script also reports linear-domain and tone-mapped PSNR/SSIM.

## Citation

If this code is useful for your research, please cite our paper.

## Acknowledgement

This code is inspired by SCTNet. We thank the authors for the nicely organized code!
