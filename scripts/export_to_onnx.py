import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

WEIGHTS_DIR = Path(
    r'D:\Kuliah\Sains Data Sem 7\Convolutional Neural Network\Tugas\Tugas Kelompok\codingan\Runingan 1\output model dan csv'
)
TEST_DATA_DIR = Path(
    r'D:\Kuliah\Sains Data Sem 7\Convolutional Neural Network\Tugas\Tugas Kelompok\codingan\data\testing'
)
OUT_MODELS_DIR = Path(
    r'D:\Kuliah\Sains Data Sem 7\Convolutional Neural Network\Tugas\Tugas Kelompok\web_pothole600\backend\models'
)
OUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 384
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
TDISP_G_MEAN = np.float32(0.26572)
TDISP_G_STD = np.float32(0.29975)


def build_deeplab_effnet_b2():
    """Membangun arsitektur DeepLabV3+ dengan encoder EfficientNet-B2 (3 kanal RGB).

    Returns:
        nn.Module: Instansi model DeepLabV3Plus PyTorch.
    """
    return smp.DeepLabV3Plus(
        encoder_name='efficientnet-b2',
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )


def build_multimodal_unet_resnet34():
    """Membangun arsitektur U-Net ResNet-34 dengan 4 kanal masukan (RGB + TDisp_G).

    Returns:
        nn.Module: Instansi model U-Net 4-kanal PyTorch.
    """
    model = smp.Unet(
        encoder_name='resnet34',
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    old_conv = model.encoder.conv1
    model.encoder.conv1 = nn.Conv2d(
        in_channels=4,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None),
    )
    return model


def prepare_rgb_tensor(rgb_path):
    """Memuat citra RGB dan menyiapkan tensor masukan ternormalisasi ImageNet berukuran (1, 3, 384, 384).

    Args:
        rgb_path (Path): Jalur berkas citra RGB.

    Returns:
        np.ndarray: Array float32 berukuran (1, 3, 384, 384).
    """
    rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(chw, dtype=np.float32)


def prepare_4ch_tensor(rgb_path, tdisp_path):
    """Memuat pasangan RGB dan TDisp lalu menyusun tensor 4-kanal berukuran (1, 4, 384, 384).

    Args:
        rgb_path (Path): Jalur berkas citra RGB.
        tdisp_path (Path): Jalur berkas citra peta disparitas TDisp.

    Returns:
        np.ndarray: Array float32 berukuran (1, 4, 384, 384).
    """
    rgb_t = prepare_rgb_tensor(rgb_path)
    tdisp = cv2.cvtColor(cv2.imread(str(tdisp_path)), cv2.COLOR_BGR2RGB)[:, :, 1]
    tdisp = cv2.resize(tdisp, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    td_norm = (tdisp.astype(np.float32) / 255.0 - TDISP_G_MEAN) / TDISP_G_STD
    td_t = td_norm[None, None, ...]
    return np.ascontiguousarray(np.concatenate([rgb_t, td_t], axis=1), dtype=np.float32)


def export_and_verify(model, ckpt_path, onnx_path, sample_np):
    """Mengekspor model PyTorch ke format ONNX dan memverifikasi kesamaan numerik outputnya.

    Args:
        model (nn.Module): Instansi model PyTorch.
        ckpt_path (Path): Jalur berkas bobot .pth.
        onnx_path (Path): Jalur tujuan berkas .onnx.
        sample_np (np.ndarray): Tensor contoh untuk ekspor dan verifikasi.

    Returns:
        tuple: Selisih maksimum probabilitas dan rata-rata latensi ONNX CPU (ms).
    """
    state = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state, strict=True)
    model.eval()

    dummy = torch.from_numpy(sample_np)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['logits'],
        dynamic_axes={'input': {0: 'batch_size'}, 'logits': {0: 'batch_size'}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_probs = torch.sigmoid(model(dummy)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    ort_logits = sess.run(['logits'], {'input': sample_np})[0]
    ort_probs = 1.0 / (1.0 + np.exp(-ort_logits))

    max_diff = float(np.max(np.abs(pt_probs - ort_probs)))

    # Benchmark CPU latency (warm-up + 10 runs)
    for _ in range(3):
        sess.run(['logits'], {'input': sample_np})
    t0 = time.perf_counter()
    for _ in range(10):
        sess.run(['logits'], {'input': sample_np})
    avg_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
    size_mb = onnx_path.stat().st_size / (1024 ** 2)

    print(
        f'[{onnx_path.name:30s}] Size={size_mb:6.2f} MB | '
        f'MaxProbDiff={max_diff:.2e} | CPU_Latency={avg_ms:6.1f} ms'
    )
    return max_diff, avg_ms


def main():
    """Menjalankan proses ekspor ONNX untuk DeepLabV3+ RGB dan U-Net ResNet34 4-Kanal."""
    sample_rgb = TEST_DATA_DIR / 'rgb' / '0124.png'
    sample_td = TEST_DATA_DIR / 'tdisp' / '0124.png'

    x_rgb = prepare_rgb_tensor(sample_rgb)
    x_4ch = prepare_4ch_tensor(sample_rgb, sample_td)

    diff_rgb, ms_rgb = export_and_verify(
        build_deeplab_effnet_b2(),
        WEIGHTS_DIR / 'm3_deeplab_effb2_rgb.pth',
        OUT_MODELS_DIR / 'deeplab_effb2_rgb.onnx',
        x_rgb,
    )
    diff_4ch, ms_4ch = export_and_verify(
        build_multimodal_unet_resnet34(),
        WEIGHTS_DIR / 'm4_unet_resnet34_4ch.pth',
        OUT_MODELS_DIR / 'unet_resnet34_4ch.onnx',
        x_4ch,
    )
    assert diff_rgb < 1e-4 and diff_4ch < 1e-4, 'Selisih numerik PyTorch vs ONNX melebihi ambang 1e-4!'
    print('Ekspor dan verifikasi ONNX selesai dengan sukses.')


if __name__ == '__main__':
    main()
