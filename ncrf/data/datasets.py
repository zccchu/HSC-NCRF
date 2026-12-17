# Data loading based on https://github.com/NVIDIA/flownet2-pytorch

import numpy as np
import torch
import torch.utils.data as data
import torch.nn.functional as F
import logging
import os
import copy
import re
from pathlib import Path
from glob import glob
import os.path as osp

from ncrf.utils import frame_utils
from ncrf.utils import dist_utils as comm
from ncrf.utils import misc
from ncrf.utils import evaluation
from .transforms import FlowAugmentor, SparseFlowAugmentor


# read all lines in a file
def read_all_lines(filename):
    with open(filename) as fp:
        lines = [line.rstrip() for line in fp.readlines()]
    return lines


class StereoDataset(data.Dataset):
    def __init__(self, aug_params=None, sparse=False, reader=None):
        self.augmentor = None
        self.sparse = sparse
        self.img_pad = aug_params.pop("img_pad", None) if aug_params is not None else None
        if aug_params is not None and "crop_size" in aug_params:
            if self.sparse:
                self.augmentor = SparseFlowAugmentor(**aug_params)
            else:
                self.augmentor = FlowAugmentor(**aug_params)

        if reader is None:
            self.disparity_reader = frame_utils.read_gen
        else:
            self.disparity_reader = reader

        self.is_test = False
        self.init_seed = False
        self.flow_list = []
        self.disparity_list = []
        self.image_list = []
        self.extra_info = []

    def __getitem__(self, index):

        sample = {}
        if self.is_test:
            img1 = frame_utils.read_gen(self.image_list[index][0])
            img2 = frame_utils.read_gen(self.image_list[index][1])
            img1 = np.array(img1).astype(np.uint8)[..., :3]
            img2 = np.array(img2).astype(np.uint8)[..., :3]
            sample['img1'] = torch.from_numpy(img1).permute(2, 0, 1).float()
            sample['img2'] = torch.from_numpy(img2).permute(2, 0, 1).float()
            sample['meta'] = self.extra_info[index]
            return sample

        if not self.init_seed:
            worker_info = torch.utils.data.get_worker_info()
            initial_seed = torch.initial_seed() % 2**31
            if worker_info is not None:
                misc.seed_all_rng(initial_seed + worker_info.id)
                self.init_seed = True

        index = index % len(self.image_list)
        disp = self.disparity_reader(self.disparity_list[index])
        if isinstance(disp, tuple):
            disp, valid = disp
        else:
            valid = disp < 512

        img1 = frame_utils.read_gen(self.image_list[index][0])
        img2 = frame_utils.read_gen(self.image_list[index][1])
        img1 = np.array(img1).astype(np.uint8)
        img2 = np.array(img2).astype(np.uint8)

        disp = np.array(disp).astype(np.float32)

        flow = np.stack([disp, np.zeros_like(disp)], axis=-1)

        # grayscale images
        if len(img1.shape) == 2:
            img1 = np.tile(img1[..., None], (1, 1, 3))
            img2 = np.tile(img2[..., None], (1, 1, 3))
        else:
            img1 = img1[..., :3]
            img2 = img2[..., :3]

        if self.augmentor is not None:
            if self.sparse:
                img1, img2, flow, valid = self.augmentor(img1, img2, flow, valid)
            else:
                img1, img2, flow = self.augmentor(img1, img2, flow)

        sample['img1'] = torch.from_numpy(img1).permute(2, 0, 1).float()
        sample['img2'] = torch.from_numpy(img2).permute(2, 0, 1).float()
        sample['disp'] = torch.from_numpy(flow).permute(2, 0, 1).float()[0]

        if self.sparse:
            valid = torch.from_numpy(valid)
        else:
            valid = sample['disp'] < 512
        sample['valid'] = valid

        if self.img_pad is not None:
            padH, padW = self.img_pad
            img1 = F.pad(img1, [padW]*2 + [padH]*2)
            img2 = F.pad(img2, [padW]*2 + [padH]*2)

        return sample

    def __mul__(self, v):
        copy_of_self = copy.deepcopy(self)
        copy_of_self.flow_list = v * copy_of_self.flow_list
        copy_of_self.image_list = v * copy_of_self.image_list
        copy_of_self.disparity_list = v * copy_of_self.disparity_list
        copy_of_self.extra_info = v * copy_of_self.extra_info
        return copy_of_self

    def __len__(self):
        return len(self.image_list)


class SceneFlowDatasets(StereoDataset):
    def __init__(
        self,
        aug_params=None,
        root='datasets/SceneFlow',
        dstype='frames_finalpass',
        things_test=False,
        things_only=False,
    ):
        super(SceneFlowDatasets, self).__init__(aug_params)
        self.root = root
        self.dstype = dstype

        if things_test:
            self._add_things("TEST")
        elif things_only:
            self._add_things("TRAIN")
        else:
            self._add_things("TRAIN")
            self._add_monkaa()
            self._add_driving()

    def _add_things(self, split='TRAIN'):
        """ Add Flythings3D data """

        original_length = len(self.disparity_list)
        root = osp.join(self.root, 'FlyingThings3D')
        left_images = sorted( glob(osp.join(root, self.dstype, split, '*/*/left/*.png')) )
        right_images = [ im.replace('left', 'right') for im in left_images ]
        disparity_images = [ im.replace(self.dstype, 'disparity').replace('.png', '.pfm') for im in left_images ]

        for img1, img2, disp in zip(left_images, right_images, disparity_images):
            self.image_list += [ [img1, img2] ]
            self.disparity_list += [ disp ]
        logging.info(f"Added {len(self.disparity_list) - original_length} from FlyingThings {self.dstype}")

    def _add_monkaa(self):
        original_length = len(self.disparity_list)
        root = osp.join(self.root, 'Monkaa')
        left_images = sorted( glob(osp.join(root, self.dstype, '*/left/*.png')) )
        right_images = [ image_file.replace('left', 'right') for image_file in left_images ]
        disparity_images = [ im.replace(self.dstype, 'disparity').replace('.png', '.pfm') for im in left_images ]

        for img1, img2, disp in zip(left_images, right_images, disparity_images):
            self.image_list += [ [img1, img2] ]
            self.disparity_list += [ disp ]
        logging.info(f"Added {len(self.disparity_list) - original_length} from Monkaa {self.dstype}")

    def _add_driving(self):
        original_length = len(self.disparity_list)
        root = osp.join(self.root, 'Driving')
        left_images = sorted( glob(osp.join(root, self.dstype, '*/*/*/left/*.png')) )
        right_images = [ image_file.replace('left', 'right') for image_file in left_images ]
        disparity_images = [ im.replace(self.dstype, 'disparity').replace('.png', '.pfm') for im in left_images ]

        for img1, img2, disp in zip(left_images, right_images, disparity_images):
            self.image_list += [ [img1, img2] ]
            self.disparity_list += [ disp ]
        logging.info(f"Added {len(self.disparity_list) - original_length} from Driving {self.dstype}")


class Carla(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/Carla'):
        super(Carla, self).__init__(aug_params, reader=frame_utils.readDispCarla)
        self.root = root

        left_images = sorted(glob(osp.join(root, f'*/generated/images_rgb/*_0.png')))
        right_images = sorted(glob(osp.join(root, f'*/generated/images_rgb/*_1.png')))
        disparity_images = sorted(glob(osp.join(root, f'*/generated/images_depth/*_20.png')))

        for img1, img2, disp in zip(left_images, right_images, disparity_images):
            self.image_list += [ [img1, img2] ]
            self.disparity_list += [ disp ]
        logging.info(f"Added {len(self.disparity_list)} From Carla")


class ETH3D(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/ETH3D', split='training'):
        super(ETH3D, self).__init__(aug_params, sparse=True)

        image1_list = sorted( glob(osp.join(root, f'two_view_{split}/*/im0.png')) )
        image2_list = sorted( glob(osp.join(root, f'two_view_{split}/*/im1.png')) )
        disp_list = sorted( glob(osp.join(root, 'two_view_training_gt/*/disp0GT.pfm')) ) if split == 'training' else [osp.join(root, 'two_view_training_gt/playground_1l/disp0GT.pfm')]*len(image1_list)

        for img1, img2, disp in zip(image1_list, image2_list, disp_list):
            self.image_list += [ [img1, img2] ]
            self.disparity_list += [ disp ]


class SintelStereo(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/SintelStereo'):
        super().__init__(aug_params, sparse=True, reader=frame_utils.readDispSintelStereo)

        image1_list = sorted( glob(osp.join(root, 'training/*_left/*/frame_*.png')) )
        image2_list = sorted( glob(osp.join(root, 'training/*_right/*/frame_*.png')) )
        disp_list = sorted( glob(osp.join(root, 'training/disparities/*/frame_*.png')) ) * 2

        for img1, img2, disp in zip(image1_list, image2_list, disp_list):
            assert img1.split('/')[-2:] == disp.split('/')[-2:]
            self.image_list += [ [img1, img2] ]
            self.disparity_list += [ disp ]


class FallingThings(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/FallingThings'):
        super().__init__(aug_params, reader=frame_utils.readDispFallingThings)
        assert os.path.exists(root)

        with open(os.path.join(root, 'filenames.txt'), 'r') as f:
            filenames = sorted(f.read().splitlines())

        image1_list = [osp.join(root, e) for e in filenames]
        image2_list = [osp.join(root, e.replace('left.jpg', 'right.jpg')) for e in filenames]
        disp_list = [osp.join(root, e.replace('left.jpg', 'left.depth.png')) for e in filenames]

        for img1, img2, disp in zip(image1_list, image2_list, disp_list):
            self.image_list += [ [img1, img2] ]
            self.disparity_list += [ disp ]


class TartanAir(StereoDataset):
    def __init__(self, aug_params=None, root='datasets', keywords=[]):
        super().__init__(aug_params, reader=frame_utils.readDispTartanAir)
        assert os.path.exists(root)

        with open(os.path.join(root, 'tartanair_filenames.txt'), 'r') as f:
            filenames = sorted(list(filter(lambda s: 'seasonsforest_winter/Easy' not in s, f.read().splitlines())))
            for kw in keywords:
                filenames = sorted(list(filter(lambda s: kw in s.lower(), filenames)))

        image1_list = [osp.join(root, e) for e in filenames]
        image2_list = [osp.join(root, e.replace('_left', '_right')) for e in filenames]
        disp_list = [osp.join(root, e.replace('image_left', 'depth_left').replace('left.png', 'left_depth.npy')) for e in filenames]

        for img1, img2, disp in zip(image1_list, image2_list, disp_list):
            self.image_list += [ [img1, img2] ]
            self.disparity_list += [ disp ]


class KITTI(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/KITTI', split='training', image_set='kitti_mix'):
        super(KITTI, self).__init__(aug_params, sparse=True, reader=frame_utils.readDispKITTI)
        assert os.path.exists(root)

        if split == 'testing':
            self.is_test = True
            if image_set == 'kitti_2012':
                root = osp.join(root, 'KITTI_2012')
                images1 = sorted(glob(osp.join(root, 'testing', 'colored_0/*_10.png')))
                images2 = sorted(glob(osp.join(root, 'testing', 'colored_1/*_10.png')))
            elif image_set == 'kitti_2015':
                root = osp.join(root, 'KITTI_2015')
                images1 = sorted(glob(osp.join(root, 'testing', 'image_2/*_10.png')))
                images2 = sorted(glob(osp.join(root, 'testing', 'image_3/*_10.png')))
            else:
                raise ValueError("Unknown dataset for test: '{}'".format(image_set))
            for img1, img2 in zip(images1, images2):
                frame_id = img1.split('/')[-1]
                self.extra_info += [ frame_id ]
                self.image_list += [ [img1, img2] ]

        else:
            kitti_dict = {
                'kitti_mix_2012_train': 'filenames/KITTI_mix_2012_train.txt',
                'kitti_mix_2015_train': 'filenames/KITTI_mix_2015_train.txt',
                'kitti_2012_val': 'filenames/KITTI_2012_val.txt',
                'kitti_2015_val': 'filenames/KITTI_2015_val.txt',
                'kitti_mix': 'filenames/KITTI_mix.txt',
                'kitti_2015_train': 'filenames/KITTI_2015_train.txt',
                'kitti_2015_trainval': 'filenames/KITTI_2015_trainval.txt',
                'kitti_2012_train': 'filenames/KITTI_2012_train.txt',
                'kitti_2012_trainval': 'filenames/KITTI_2012_trainval.txt',
                'vkitti2_train': 'filenames/VKITTI2_train.txt',
                'vkitti2_val': 'filenames/VKITTI2_val.txt',
            }

            assert image_set in kitti_dict.keys()
            data_filename = kitti_dict[image_set]

            self._root_12 = os.path.join(root, 'KITTI_2012')
            self._root_15 = os.path.join(root, 'KITTI_2015')
            self._datasets_root = os.path.dirname(root)

            self.load_path(data_filename)

    def load_path(self, list_filename):
        lines = read_all_lines(list_filename)
        splits = [line.split() for line in lines]
        skipped_count = 0
        for line in splits:
            if line[0].startswith('vkitti_2.0.3'):
                root = self._datasets_root
            else:
                left_name = line[0].split('/')[1]
                if left_name.startswith('image'):
                    root = self._root_15
                else:
                    root = self._root_12
            img1 = os.path.join(root, line[0])
            img2 = os.path.join(root, line[1])
            if not os.path.exists(img1) or not os.path.exists(img2):
                skipped_count += 1
                continue
            self.image_list += [[img1, img2]]
            if len(line) > 2:
                disp = os.path.join(root, line[2])
                if not os.path.exists(disp):
                    skipped_count += 1
                    continue
                self.disparity_list += [disp]
            else:
                self.disparity_list += [None]
            frame_id = img1.split('/')[-1]
            self.extra_info += [frame_id]
        if skipped_count > 0:
            logging.getLogger(__name__).warning(
                "Skipped %d samples due to missing files in %s", skipped_count, list_filename
            )


class WHUStereo(StereoDataset):
    """WHU Stereo dataset loader.

    Supported layouts under ``root`` (only ``train`` / ``test``; ``inaccurate_train`` is ignored):

    1) RSMT flat (``datasets/WHU_stereo``):
       ``<root>/<train|test>/left_right/{PREFIX}_left_{ID}.tif``
       ``<root>/<train|test>/left_right/{PREFIX}_right_{ID}.tif``
       ``<root>/<train|test>/disparity/{PREFIX}_disparity_{ID}.tif``

    2) Scene folders (``datasets/WHU_stereo_dataset``):
       ``<root>/<train|test>/<scene>/{Left,Right,Disparity}/xxxx.png``
    """

    _LEFT_NAME_RE = re.compile(r"^(.+)_left_(.+)\.(tif|tiff|png)$", re.I)

    def __init__(self, aug_params=None, root="datasets/WHU_stereo_dataset", split="train", index_file=None):
        super().__init__(aug_params, sparse=True, reader=frame_utils.readDispWHU)
        assert osp.isdir(root), f"WHU root not found: {root}"
        assert split in ("train", "test"), f"WHUStereo split must be train or test, got {split}"
        subset = "train" if split == "train" else "test"
        flat_lr = osp.join(root, subset, "left_right")
        if osp.isdir(flat_lr):
            self._load_flat_layout(root, subset)
            layout = "flat"
        else:
            self._load_scene_layout(root, subset, index_file)
            layout = "scene"
        logging.info(
            "WHUStereo split=%s layout=%s: %d pairs (root=%s)",
            split, layout, len(self.image_list), root,
        )

    @staticmethod
    def _find_disparity(disp_dir, prefix, idx):
        for ext in ("tif", "tiff", "png"):
            cand = osp.join(disp_dir, f"{prefix}_disparity_{idx}.{ext}")
            if osp.isfile(cand):
                return cand
        return None

    def _load_flat_layout(self, root, subset):
        lr_dir = osp.join(root, subset, "left_right")
        disp_dir = osp.join(root, subset, "disparity")
        assert osp.isdir(disp_dir), f"WHU flat layout missing disparity dir: {disp_dir}"
        for lf in sorted(glob(osp.join(lr_dir, "*"))):
            base = osp.basename(lf)
            m = self._LEFT_NAME_RE.match(base)
            if not m:
                continue
            prefix, idx, ext = m.group(1), m.group(2), m.group(3)
            rf = osp.join(lr_dir, f"{prefix}_right_{idx}.{ext}")
            df = self._find_disparity(disp_dir, prefix, idx)
            if not osp.isfile(rf) or df is None:
                continue
            self.image_list.append([lf, rf])
            self.disparity_list.append(df)

    def _load_scene_layout(self, root, subset, index_file):
        idx_path = osp.join(root, index_file or (f"{subset}_index.txt"))
        if osp.isfile(idx_path):
            scenes = [ln.strip() for ln in read_all_lines(idx_path) if ln.strip() and not ln.strip().startswith("#")]
        else:
            scenes = sorted(
                d for d in os.listdir(osp.join(root, subset))
                if osp.isdir(osp.join(root, subset, d))
            )
            logging.warning("WHUStereo: index file %s not found, using all scenes under %s", idx_path, subset)

        for scene in scenes:
            scene_root = osp.join(root, subset, scene)
            if not osp.isdir(scene_root):
                continue
            left_dir = osp.join(scene_root, "Left")
            if not osp.isdir(left_dir):
                continue
            for lf in sorted(glob(osp.join(left_dir, "*.png"))):
                base = osp.basename(lf)
                rf = osp.join(scene_root, "Right", base)
                df = osp.join(scene_root, "Disparity", base)
                if not osp.isfile(rf) or not osp.isfile(df):
                    continue
                self.image_list.append([lf, rf])
                self.disparity_list.append(df)


class US3D(StereoDataset):
    """
    US3D split dataset:
    <root>/<train|val|test>/img/*_{LEFT|RIGHT}_RGB.tif
    <root>/<train|val|test>/disp/*_LEFT_DSP.tif
    """

    def __init__(self, aug_params=None, root="datasets/US3D", split="train"):
        super().__init__(aug_params, sparse=True, reader=frame_utils.readDispUS3D)
        assert osp.isdir(root), f"US3D root not found: {root}"
        assert split in ("train", "val", "test"), f"US3D split invalid: {split}"

        img_dir = osp.join(root, split, "img")
        disp_dir = osp.join(root, split, "disp")
        assert osp.isdir(img_dir), f"US3D image dir not found: {img_dir}"
        assert osp.isdir(disp_dir), f"US3D disparity dir not found: {disp_dir}"

        for fn in sorted(os.listdir(disp_dir)):
            if not fn.lower().endswith((".tif", ".tiff")):
                continue
            if not fn.endswith("_LEFT_DSP.tif"):
                continue
            sid = fn[:-len("_LEFT_DSP.tif")]
            lf = osp.join(img_dir, f"{sid}_LEFT_RGB.tif")
            rf = osp.join(img_dir, f"{sid}_RIGHT_RGB.tif")
            df = osp.join(disp_dir, fn)
            if not osp.isfile(lf) or not osp.isfile(rf):
                continue
            self.image_list.append([lf, rf])
            self.disparity_list.append(df)
        logging.info("US3D split=%s: %d pairs (root=%s)", split, len(self.image_list), root)


class GaoFen7Stereo(StereoDataset):
    """GaoFen-7 stereo dataset (WHU GF-7 Yingde subset).

    Layout under ``root``:

    ``<root>/<train|test>/left/{ID}_block_BW.tiff``
    ``<root>/<train|test>/right/{ID}_block_FW.tiff``
    ``<root>/<train|test>/disp/{ID}_disparityMap.tiff``
    """

    _LEFT_NAME_RE = re.compile(r"^(\d+)_block_BW\.(tif|tiff)$", re.I)

    def __init__(self, aug_params=None, root="datasets/GaoFen7", split="train", skip_empty=True):
        super().__init__(aug_params, sparse=True, reader=frame_utils.readDispGaoFen7)
        assert osp.isdir(root), f"GaoFen7 root not found: {root}"
        assert split in ("train", "test"), f"GaoFen7 split must be train or test, got {split}"

        left_dir = osp.join(root, split, "left")
        right_dir = osp.join(root, split, "right")
        disp_dir = osp.join(root, split, "disp")
        assert osp.isdir(left_dir), f"GaoFen7 left dir not found: {left_dir}"
        assert osp.isdir(right_dir), f"GaoFen7 right dir not found: {right_dir}"
        assert osp.isdir(disp_dir), f"GaoFen7 disp dir not found: {disp_dir}"

        skipped = 0
        for lf in sorted(glob(osp.join(left_dir, "*"))):
            base = osp.basename(lf)
            m = self._LEFT_NAME_RE.match(base)
            if not m:
                continue
            sid, ext = m.group(1), m.group(2)
            rf = osp.join(right_dir, f"{sid}_block_FW.{ext}")
            df = osp.join(disp_dir, f"{sid}_disparityMap.{ext}")
            if not osp.isfile(rf) or not osp.isfile(df):
                continue
            if skip_empty:
                disp, valid = frame_utils.readDispGaoFen7(df)
                if not np.any(valid):
                    skipped += 1
                    continue
            self.image_list.append([lf, rf])
            self.disparity_list.append(df)

        logging.info(
            "GaoFen7 split=%s: %d pairs (root=%s, skipped_empty=%d)",
            split, len(self.image_list), root, skipped,
        )


class Middlebury(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/Middlebury', split='F'):
        super(Middlebury, self).__init__(aug_params, sparse=True, reader=frame_utils.readDispMiddlebury)
        assert os.path.exists(root)
        assert split in ["F", "H", "Q", "2014"]
        if split == "2014": # datasets/Middlebury/2014/Pipes-perfect/im0.png
            scenes = list((Path(root) / "2014").glob("*"))
            for scene in scenes:
                for s in ["E","L",""]:
                    self.image_list += [ [str(scene / "im0.png"), str(scene / f"im1{s}.png")] ]
                    self.disparity_list += [ str(scene / "disp0.pfm") ]
        else:
            lines = list(map(osp.basename, glob(os.path.join(root, "MiddEval3/trainingF/*"))))
            lines = list(filter(lambda p: any(s in p.split('/') for s in Path(os.path.join(root, "MiddEval3/official_train.txt")).read_text().splitlines()), lines))
            image1_list = sorted([os.path.join(root, "MiddEval3", f'training{split}', f'{name}/im0.png') for name in lines])
            image2_list = sorted([os.path.join(root, "MiddEval3", f'training{split}', f'{name}/im1.png') for name in lines])
            disp_list = sorted([os.path.join(root, "MiddEval3", f'training{split}', f'{name}/disp0GT.pfm') for name in lines])
            assert len(image1_list) == len(image2_list) == len(disp_list) > 0, [image1_list, split]
            for img1, img2, disp in zip(image1_list, image2_list, disp_list):
                self.image_list += [ [img1, img2] ]
                self.disparity_list += [ disp ]


def build_train_loader(cfg):
    """ Create the data loader for the corresponding training set """
    crop_size = cfg.DATASETS.CROP_SIZE
    spatial_scale = cfg.DATASETS.SPATIAL_SCALE
    yjitter = cfg.DATASETS.YJITTER
    aug_params = {'crop_size': list(crop_size), 'min_scale': spatial_scale[0], 'max_scale': spatial_scale[1], 'do_flip': False, 'yjitter': yjitter}
    if cfg.DATASETS.SATURATION_RANGE is not None:
        aug_params["saturation_range"] = cfg.DATASETS.SATURATION_RANGE
    if cfg.DATASETS.IMG_GAMMA is not None:
        aug_params["gamma"] = cfg.DATASETS.IMG_GAMMA
    if cfg.DATASETS.DO_FLIP is not None:
        aug_params["do_flip"] = cfg.DATASETS.DO_FLIP

    whu_random_crop = getattr(cfg.DATASETS, "WHU_RANDOM_CROP", None)
    random_crop_default = getattr(cfg.DATASETS, "RANDOM_CROP", True)
    whu_spatial_crop = getattr(cfg.DATASETS, "WHU_SPATIAL_CROP", None)
    spatial_crop_default = getattr(cfg.DATASETS, "SPATIAL_CROP", True)

    train_dataset = None
    logger = logging.getLogger(__name__)
    for dataset_name in cfg.DATASETS.TRAIN:
        ds_aug = dict(aug_params)
        if whu_random_crop is not None and str(dataset_name).startswith("whu_"):
            ds_aug["random_crop"] = whu_random_crop
        else:
            ds_aug["random_crop"] = random_crop_default
        if whu_spatial_crop is not None and str(dataset_name).startswith("whu_"):
            ds_aug["spatial_crop"] = whu_spatial_crop
        else:
            ds_aug["spatial_crop"] = spatial_crop_default

        if dataset_name.startswith("middlebury_"):
            new_dataset = Middlebury(ds_aug, split=dataset_name.replace('middlebury_', ''))
        elif dataset_name == 'sceneflow':
            sf_root = getattr(cfg.DATASETS, "SCENEFLOW_ROOT", "") or "datasets/SceneFlow"
            new_dataset = SceneFlowDatasets(ds_aug, root=sf_root, dstype='frames_finalpass')
            logger.info(f"Adding {len(new_dataset)} samples from SceneFlow")
        elif dataset_name == 'flyingthings3d':
            sf_root = getattr(cfg.DATASETS, "SCENEFLOW_ROOT", "") or "datasets/SceneFlow"
            new_dataset = SceneFlowDatasets(
                ds_aug, root=sf_root, dstype='frames_finalpass', things_only=True
            )
            logger.info(f"Adding {len(new_dataset)} samples from FlyingThings3D (train only)")
        elif 'kitti' in dataset_name:
            new_dataset = KITTI(ds_aug, image_set=dataset_name)
            logger.info(f"Adding {len(new_dataset)} samples from KITTI")
        elif dataset_name == 'sintel_stereo':
            new_dataset = SintelStereo(ds_aug) * 140
            logger.info(f"Adding {len(new_dataset)} samples from Sintel Stereo")
        elif dataset_name == 'falling_things':
            new_dataset = FallingThings(ds_aug) * 5
            logger.info(f"Adding {len(new_dataset)} samples from FallingThings")
        elif dataset_name.startswith('tartan_air'):
            new_dataset = TartanAir(ds_aug, keywords=dataset_name.split('_')[2:])
            logger.info(f"Adding {len(new_dataset)} samples from Tartain Air")
        elif dataset_name == "carla":
            new_dataset = Carla(ds_aug)
            logger.info(f"Adding {len(new_dataset)} samples from Carla")
        elif dataset_name == "whu_stereo":
            whu_root = getattr(cfg.DATASETS, "WHU_ROOT", "") or ""
            assert whu_root, "DATASETS.WHU_ROOT must be set for whu_stereo"
            new_dataset = WHUStereo(ds_aug, root=whu_root, split="train")
            logger.info(f"Adding {len(new_dataset)} samples from WHU Stereo (train)")
        elif dataset_name == "us3d_train":
            uroot = getattr(cfg.DATASETS, "US3D_ROOT", "") or ""
            assert uroot, "DATASETS.US3D_ROOT must be set for us3d_train"
            new_dataset = US3D(ds_aug, root=uroot, split="train")
            logger.info(f"Adding {len(new_dataset)} samples from US3D (train)")
        elif dataset_name == "us3d_trainval":
            uroot = getattr(cfg.DATASETS, "US3D_ROOT", "") or ""
            assert uroot, "DATASETS.US3D_ROOT must be set for us3d_trainval"
            train_ds = US3D(ds_aug, root=uroot, split="train")
            val_ds = US3D(ds_aug, root=uroot, split="val")
            new_dataset = train_ds + val_ds
            logger.info(f"Adding {len(new_dataset)} samples from US3D (train+val)")
        elif dataset_name == "gaofen7":
            gf_root = getattr(cfg.DATASETS, "GAOFEN7_ROOT", "") or ""
            assert gf_root, "DATASETS.GAOFEN7_ROOT must be set for gaofen7"
            new_dataset = GaoFen7Stereo(ds_aug, root=gf_root, split="train")
            logger.info(f"Adding {len(new_dataset)} samples from GaoFen7 (train)")
        train_dataset = new_dataset if train_dataset is None else train_dataset + new_dataset

    world_size = comm.get_world_size()
    total_batch_size = cfg.SOLVER.IMS_PER_BATCH
    assert (
        total_batch_size > 0 and total_batch_size % world_size == 0
    ), "Total batch size ({}) must be divisible by the number of gpus ({})".format(
        total_batch_size, world_size
    )
    batch_size = cfg.SOLVER.IMS_PER_BATCH // world_size

    if world_size > 1:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset,
            num_replicas=comm.get_world_size(),
            rank=comm.get_rank())
        shuffle = False
    else:
        train_sampler = None
        shuffle = False
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size,
                                               shuffle=shuffle, num_workers=cfg.DATALOADER.NUM_WORKERS,
                                               pin_memory=True, drop_last=True,
                                               sampler=train_sampler)

    return train_loader, train_sampler


def build_val_loader(cfg, dataset_name):
    logger = logging.getLogger(__name__)
    if dataset_name == 'things':
        sf_root = getattr(cfg.DATASETS, "SCENEFLOW_ROOT", "") or "datasets/SceneFlow"
        val_dataset = SceneFlowDatasets(
            root=sf_root, dstype='frames_finalpass', things_test=True
        )
        logger.info('Number of validation image pairs: %d' % len(val_dataset))
    elif 'kitti' in dataset_name:
        # perform validation using the KITTI (train) split
        val_dataset = KITTI(image_set=dataset_name)
        logger.info('Number of validation image pairs: %d' % len(val_dataset))
    elif dataset_name == 'eth3d':
        val_dataset = ETH3D(split='training')
        logger.info('Number of validation image pairs: %d' % len(val_dataset))
    elif dataset_name.startswith("middlebury_"):
        val_dataset = Middlebury(split=dataset_name.replace('middlebury_', ''))
        logger.info('Number of validation image pairs: %d' % len(val_dataset))
    elif dataset_name == "whu_stereo_test":
        whu_root = getattr(cfg.DATASETS, "WHU_ROOT", "") or ""
        assert whu_root, "DATASETS.WHU_ROOT must be set for whu_stereo_test"
        val_dataset = WHUStereo(aug_params=None, root=whu_root, split="test")
        logger.info('Number of validation image pairs (WHU test): %d' % len(val_dataset))
    elif dataset_name in ("us3d_val", "us3d_test"):
        uroot = getattr(cfg.DATASETS, "US3D_ROOT", "") or ""
        assert uroot, f"DATASETS.US3D_ROOT must be set for {dataset_name}"
        sp = "val" if dataset_name == "us3d_val" else "test"
        val_dataset = US3D(aug_params=None, root=uroot, split=sp)
        logger.info('Number of validation image pairs (US3D %s): %d' % (sp, len(val_dataset)))
    elif dataset_name == "gaofen7_test":
        gf_root = getattr(cfg.DATASETS, "GAOFEN7_ROOT", "") or ""
        assert gf_root, "DATASETS.GAOFEN7_ROOT must be set for gaofen7_test"
        val_dataset = GaoFen7Stereo(aug_params=None, root=gf_root, split="test")
        logger.info('Number of validation image pairs (GaoFen7 test): %d' % len(val_dataset))
    else:
        raise ValueError("Unknown dataset: '{}'".format(dataset_name))

    world_size = comm.get_world_size()
    if world_size > 1:
        val_sampler = evaluation.InferenceSampler(len(val_dataset))
    else:
        val_sampler = None
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1,
                                             num_workers=cfg.DATALOADER.NUM_WORKERS,
                                             pin_memory=True, drop_last=False,
                                             sampler=val_sampler)
    return val_loader
