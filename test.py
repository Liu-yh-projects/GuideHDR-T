import os
import os.path as osp
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from dataset.dataset_sig17 import Img_Dataset
from models.guidehdr_t import GuideHDRT
from train import test_single_img
from utils.checkpoint import load_state_dict_compatible
from utils.utils import *

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TEST_DIR = str(PROJECT_ROOT / 'data' / 'Kalantari17_dataset' / 'Test')
DEFAULT_SAVE_DIR = str(PROJECT_ROOT / 'results' / 'guidehdr_t')
DEFAULT_CHECKPOINT = str(PROJECT_ROOT / 'pretrain_model' / 'guidehdr_t.pth')


def build_test_datasets(root_dir, patch_size):
    datasets = []
    for scene_dir, _, files in os.walk(root_dir):
        if 'exposure.txt' not in files or 'HDRImg.hdr' not in files:
            continue

        ldr_file_path = list_all_files_sorted(scene_dir, '.tif')
        if len(ldr_file_path) < 3:
            print(f"Skip {scene_dir}: need at least 3 tif images.")
            continue

        scene_name = osp.relpath(scene_dir, root_dir).replace(os.sep, '_')
        exposure_file_path = osp.join(scene_dir, 'exposure.txt')
        datasets.append((scene_name, Img_Dataset(ldr_file_path, scene_dir, exposure_file_path, patch_size)))

    if not datasets:
        raise FileNotFoundError(
            f"No valid test scenes found in {root_dir}. "
            "Each scene should contain exposure.txt, HDRImg.hdr and at least 3 .tif images."
        )

    return sorted(datasets, key=lambda item: item[0])


parser = argparse.ArgumentParser(description="Test Setting")
parser.add_argument("--dataset_dir", type=str, default=DEFAULT_TEST_DIR,
                        help='dataset directory')
parser.add_argument('--no_cuda', action='store_true', default=False,
                        help='disables CUDA training')
parser.add_argument('--test_batch_size', type=int, default=1, metavar='N',
                        help='testing batch size (default: 1)')
parser.add_argument('--num_workers', type=int, default=1, metavar='N',
                        help='number of workers to fetch data (default: 1)')
parser.add_argument('--patch_size', type=int, default=256)
parser.add_argument('--pretrained_model', type=str, default=DEFAULT_CHECKPOINT)
parser.add_argument('--save_results', action='store_true', default=True)
parser.add_argument('--save_dir', type=str, default=DEFAULT_SAVE_DIR)




def main():

    # Settings
    args = parser.parse_args()


    # pretrained_model
    print(">>>>>>>>> Start Testing >>>>>>>>>")
    print("Load weights from: ", args.pretrained_model)
    print(args.patch_size)

    # cuda and devices
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    print(device)
    print(f"Available GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    upscale = 4
    window_size = 8
    height = (256 // upscale // window_size + 1) * window_size
    width = (256 // upscale // window_size + 1) * window_size

    model = GuideHDRT(img_size=(height, width), in_chans=18,
                      window_size=window_size, img_range=1., depths=[6, 6, 6, 6],
                      embed_dim=60, num_heads=[6, 6, 6, 6], mlp_ratio=2,
                      upsampler='pixelshuffledirect').to(device)
    model = nn.DataParallel(model)
    checkpoint = torch.load(args.pretrained_model, map_location='cpu')
    missing, unexpected = load_state_dict_compatible(model, checkpoint, strict=False)
    if missing or unexpected:
        print(f"Checkpoint loaded with missing={len(missing)}, unexpected={len(unexpected)} keys.")
    model.eval()

    datasets = build_test_datasets(args.dataset_dir, args.patch_size)
    psnr_l = AverageMeter()
    ssim_l = AverageMeter()
    psnr_mu = AverageMeter()
    ssim_mu = AverageMeter()
    for idx, (scene_name, img_dataset) in enumerate(datasets):


        pred_img, label = test_single_img(model, img_dataset, device)

        pred_hdr = pred_img.copy()
        pred_hdr = pred_hdr.transpose(1, 2, 0)[..., ::-1]

        # psnr-l and psnr-\mu

        scene_psnr_l = peak_signal_noise_ratio(label, pred_img, data_range=1.0)
        label_mu = range_compressor(label)
        pred_img_mu = range_compressor(pred_img)
        scene_psnr_mu = peak_signal_noise_ratio(label_mu, pred_img_mu, data_range=1.0)


        # ssim-l
        pred_img = np.clip(pred_img * 255.0, 0., 255.).transpose(1, 2, 0)
        label = np.clip(label * 255.0, 0., 255.).transpose(1, 2, 0)
        scene_ssim_l = calculate_ssim(pred_img, label)
        # ssim-\mu
        pred_img_mu = np.clip(pred_img_mu * 255.0, 0., 255.).transpose(1, 2, 0)
        label_mu = np.clip(label_mu * 255.0, 0., 255.).transpose(1, 2, 0)
        scene_ssim_mu = calculate_ssim(pred_img_mu, label_mu)

        psnr_l.update(scene_psnr_l)
        ssim_l.update(scene_ssim_l)
        psnr_mu.update(scene_psnr_mu)
        ssim_mu.update(scene_ssim_mu)


        print(f' {idx} | {scene_name} | 'f'PSNR_mu: {scene_psnr_mu:.4f}  PSNR_l: {scene_psnr_l:.4f} | SSIM_mu: {scene_ssim_mu:.4f}  SSIM_l: {scene_ssim_l:.4f}')

        # save results
        if args.save_results:
            if not osp.exists(args.save_dir):
                os.makedirs(args.save_dir)
            cv2.imwrite(os.path.join(args.save_dir, '{}_pred.png'.format(scene_name)), pred_img_mu)
            cv2.imwrite(os.path.join(args.save_dir, '{}_pred.hdr'.format(scene_name)), pred_hdr[:, :, ::-1])
            cv2.imwrite(os.path.join(args.save_dir, '{}_gt.png'.format(scene_name)), label_mu)

    print("Average PSNR_mu: {:.4f}  PSNR_l: {:.4f}".format(psnr_mu.avg, psnr_l.avg))
    print("Average SSIM_mu: {:.4f}  SSIM_l: {:.4f}".format(ssim_mu.avg, ssim_l.avg))
    print(">>>>>>>>> Finish Testing >>>>>>>>>")


if __name__ == '__main__':
    main()
