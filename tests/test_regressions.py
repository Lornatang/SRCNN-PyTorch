import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch.utils.tensorboard  # noqa: F401
except Exception:
    _tb = types.ModuleType('torch.utils.tensorboard')

    class _SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

    _tb.SummaryWriter = _SummaryWriter
    sys.modules['torch.utils.tensorboard'] = _tb
    torch.utils.tensorboard = _tb

import config
import inference
import model as srcnn_model
import train

_MISSING = object()


def set_attrs(obj, **attrs):
    old = {key: getattr(obj, key, _MISSING) for key in attrs}
    for key, value in attrs.items():
        setattr(obj, key, value)

    def restore():
        for key, value in old.items():
            if value is _MISSING:
                delattr(obj, key)
            else:
                setattr(obj, key, value)

    return restore


class InferenceUpsamplingTests(unittest.TestCase):
    def test_inference_upsamples_lr_y_and_chroma_before_saving(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / 'lr.png'
            output_path = tmp_path / 'sr.png'
            weights_path = tmp_path / 'srcnn.pth.tar'
            lr_height, lr_width = 12, 16
            lr_image = np.zeros((lr_height, lr_width, 3), dtype=np.uint8)
            lr_image[..., 0] = np.linspace(0, 255, lr_width, dtype=np.uint8)[None, :]
            lr_image[..., 1] = np.linspace(0, 255, lr_height, dtype=np.uint8)[:, None]
            lr_image[..., 2] = 128
            self.assertTrue(cv2.imwrite(str(input_path), lr_image))
            net = srcnn_model.SRCNN()
            torch.save({'state_dict': net.state_dict()}, str(weights_path))
            restore = set_attrs(config, device=torch.device('cpu'), upscale_factor=2)
            self.addCleanup(restore)

            inference.main(SimpleNamespace(
                inputs_path=str(input_path),
                output_path=str(output_path),
                weights_path=str(weights_path),
            ))

            output = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(output)
            self.assertEqual(output.shape, (lr_height * 2, lr_width * 2, 3))


class ValidationAndBestCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.old_cwd)
        restore = set_attrs(
            config,
            device=torch.device('cpu'),
            exp_name='srcnn_test',
            epochs=2,
            resume='',
        )
        self.addCleanup(restore)

    def test_load_dataset_builds_valid_loader_from_valid_dir(self):
        dataset_calls = []
        prefetcher_calls = []

        class FakeDataset:
            def __init__(self, *args, **kwargs):
                dataset_calls.append(args)

        class FakeTestDataset:
            def __init__(self, *args, **kwargs):
                dataset_calls.append(('test',) + args)

        class FakeLoader:
            def __init__(self, dataset, **kwargs):
                self.dataset = dataset

        def fake_prefetcher(loader, device):
            prefetcher_calls.append((loader.dataset, device))
            return ('prefetcher', len(prefetcher_calls))

        restore = set_attrs(
            config,
            train_image_dir='/tmp/train',
            valid_image_dir='/tmp/valid',
            test_lr_image_dir='/tmp/test_lr',
            test_hr_image_dir='/tmp/test_hr',
            image_size=32,
            upscale_factor=2,
            batch_size=4,
            num_workers=0,
        )
        self.addCleanup(restore)
        with mock.patch.object(train, 'TrainValidImageDataset', FakeDataset), \
                mock.patch.object(train, 'TestImageDataset', FakeTestDataset), \
                mock.patch.object(train, 'DataLoader', FakeLoader), \
                mock.patch.object(train, 'CUDAPrefetcher', fake_prefetcher):
            result = train.load_dataset()

        self.assertEqual(len(result), 3)
        self.assertEqual(dataset_calls[0], ('/tmp/train', 32, 2, 'Train'))
        self.assertEqual(dataset_calls[1], ('/tmp/valid', 32, 2, 'Valid'))
        self.assertEqual(dataset_calls[2], ('test', '/tmp/test_lr', '/tmp/test_hr', 2))

    def test_best_checkpoint_follows_valid_not_test(self):
        calls = []
        metrics = {
            'Valid': [(20.0, 0.80), (25.0, 0.85)],
            'Test': [(40.0, 0.95), (30.0, 0.90)],
        }

        def fake_validate(model, prefetcher, epoch, writer, psnr_model, ssim_model, mode):
            calls.append((mode, epoch))
            return metrics[mode][epoch]

        with mock.patch.object(train, 'load_dataset', lambda: (object(), object(), object())), \
                mock.patch.object(train, 'train', lambda *args, **kwargs: None), \
                mock.patch.object(train, 'validate', fake_validate):
            train.main()

        self.assertEqual(calls, [('Valid', 0), ('Test', 0), ('Valid', 1), ('Test', 1)])
        checkpoint = torch.load('results/srcnn_test/best.pth.tar', map_location='cpu', weights_only=False)
        self.assertEqual(checkpoint['epoch'], 2)
        self.assertEqual(checkpoint['best_psnr'], 25.0)
        self.assertEqual(checkpoint['best_ssim'], 0.85)


if __name__ == '__main__':
    unittest.main(verbosity=2)
