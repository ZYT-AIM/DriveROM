import math, warnings
import torch, torchvision, imageio, os
import imageio.v3 as iio
from PIL import Image
import torchaudio
import json
import numpy as np


class DataProcessingPipeline:
    def __init__(self, operators=None):
        self.operators: list[DataProcessingOperator] = [] if operators is None else operators
        
    def __call__(self, data):
        for operator in self.operators:
            data = operator(data)
        return data
    
    def __rshift__(self, pipe):
        if isinstance(pipe, DataProcessingOperator):
            pipe = DataProcessingPipeline([pipe])
        return DataProcessingPipeline(self.operators + pipe.operators)


class DataProcessingOperator:
    def __call__(self, data):
        raise NotImplementedError("DataProcessingOperator cannot be called directly.")
    
    def __rshift__(self, pipe):
        if isinstance(pipe, DataProcessingOperator):
            pipe = DataProcessingPipeline([pipe])
        return DataProcessingPipeline([self]).__rshift__(pipe)


class DataProcessingOperatorRaw(DataProcessingOperator):
    def __call__(self, data):
        return data


class ToInt(DataProcessingOperator):
    def __call__(self, data):
        return int(data)


class ToFloat(DataProcessingOperator):
    def __call__(self, data):
        return float(data)


class ToStr(DataProcessingOperator):
    def __init__(self, none_value=""):
        self.none_value = none_value
    
    def __call__(self, data):
        if data is None: data = self.none_value
        return str(data)


class LoadImage(DataProcessingOperator):
    def __init__(self, convert_RGB=True, convert_RGBA=False):
        self.convert_RGB = convert_RGB
        self.convert_RGBA = convert_RGBA
    
    def __call__(self, data: str):
        image = Image.open(data)
        if self.convert_RGB: image = image.convert("RGB")
        if self.convert_RGBA: image = image.convert("RGBA")
        return image


class ImageCropAndResize(DataProcessingOperator):
    def __init__(self, height=None, width=None, max_pixels=None, height_division_factor=1, width_division_factor=1):
        self.height = height
        self.width = width
        self.max_pixels = max_pixels
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor

    def crop_and_resize(self, image, target_height, target_width):
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        image = torchvision.transforms.functional.center_crop(image, (target_height, target_width))
        return image
    
    def get_height_width(self, image):
        if self.height is None or self.width is None:
            width, height = image.size
            if width * height > self.max_pixels:
                scale = (width * height / self.max_pixels) ** 0.5
                height, width = int(height / scale), int(width / scale)
            height = height // self.height_division_factor * self.height_division_factor
            width = width // self.width_division_factor * self.width_division_factor
        else:
            height, width = self.height, self.width
        return height, width
    
    def __call__(self, data: Image.Image):
        image = self.crop_and_resize(data, *self.get_height_width(data))
        return image


class ToList(DataProcessingOperator):
    def __call__(self, data):
        return [data]
    

class FrameSamplerByRateMixin:
    def __init__(self, num_frames=81, time_division_factor=4, time_division_remainder=1, frame_rate=24, fix_frame_rate=False):
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        self.frame_rate = frame_rate
        self.fix_frame_rate = fix_frame_rate

    def get_reader(self, data: str):
        return imageio.get_reader(data)

    def get_available_num_frames(self, reader):
        if not self.fix_frame_rate:
            return reader.count_frames()
        meta_data = reader.get_meta_data()
        total_original_frames = int(reader.count_frames())
        duration = meta_data["duration"] if "duration" in meta_data else total_original_frames / meta_data['fps']
        total_available_frames = math.floor(duration * self.frame_rate)
        return int(total_available_frames)

    def get_num_frames(self, reader):
        num_frames = self.num_frames
        total_frames = self.get_available_num_frames(reader)
        if int(total_frames) < num_frames:
            num_frames = total_frames
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames

    def map_single_frame_id(self, new_sequence_id: int, raw_frame_rate: float, total_raw_frames: int) -> int:
        if not self.fix_frame_rate:
            return new_sequence_id
        target_time_in_seconds = new_sequence_id / self.frame_rate
        raw_frame_index_float = target_time_in_seconds * raw_frame_rate
        frame_id = int(round(raw_frame_index_float))        
        frame_id = min(frame_id, total_raw_frames - 1)
        return frame_id


class LoadVideo(DataProcessingOperator, FrameSamplerByRateMixin):
    def __init__(self, num_frames=81, time_division_factor=4, time_division_remainder=1, frame_processor=lambda x: x, frame_rate=24, fix_frame_rate=False):
        FrameSamplerByRateMixin.__init__(self, num_frames, time_division_factor, time_division_remainder, frame_rate, fix_frame_rate)
        # frame_processor is build in the video loader for high efficiency.
        self.frame_processor = frame_processor

    def __call__(self, data: str):
        reader = self.get_reader(data)
        raw_frame_rate = reader.get_meta_data()['fps']
        num_frames = self.get_num_frames(reader)
        total_raw_frames = reader.count_frames()
        frames = []
        for frame_id in range(num_frames):
            frame_id = self.map_single_frame_id(frame_id, raw_frame_rate, total_raw_frames)
            frame = reader.get_data(frame_id)
            frame = Image.fromarray(frame)
            frame = self.frame_processor(frame)
            frames.append(frame)
        reader.close()
        return frames


class SequencialProcess(DataProcessingOperator):
    def __init__(self, operator=lambda x: x):
        self.operator = operator
        
    def __call__(self, data):
        return [self.operator(i) for i in data]


class LoadGIF(DataProcessingOperator):
    def __init__(self, num_frames=81, time_division_factor=4, time_division_remainder=1, frame_processor=lambda x: x):
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        # frame_processor is build in the video loader for high efficiency.
        self.frame_processor = frame_processor

    def get_num_frames(self, path):
        num_frames = self.num_frames
        images = iio.imread(path, mode="RGB")
        if len(images) < num_frames:
            num_frames = len(images)
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames
        
    def __call__(self, data: str):
        num_frames = self.get_num_frames(data)
        frames = []
        images = iio.imread(data, mode="RGB")
        for img in images:
            frame = Image.fromarray(img)
            frame = self.frame_processor(frame)
            frames.append(frame)
            if len(frames) >= num_frames:
                break
        return frames


class RouteByExtensionName(DataProcessingOperator):
    def __init__(self, operator_map):
        self.operator_map = operator_map
        
    def __call__(self, data: str):
        file_ext_name = data.split(".")[-1].lower()
        for ext_names, operator in self.operator_map:
            if ext_names is None or file_ext_name in ext_names:
                return operator(data)
        raise ValueError(f"Unsupported file: {data}")


class RouteByType(DataProcessingOperator):
    def __init__(self, operator_map):
        self.operator_map = operator_map

    def __call__(self, data):
        for dtype, operator in self.operator_map:
            if dtype is None or isinstance(data, dtype):
                return operator(data)
        raise ValueError(f"Unsupported data: {data}")


class RouteByPathType(DataProcessingOperator):
    """Route based on whether path is a file or directory.

    Usage:
        RouteByPathType(
            file_operator=LoadVideo(...),
            dir_operator=LoadImageSequence(...)
        )
    """
    def __init__(self, file_operator, dir_operator):
        self.file_operator = file_operator
        self.dir_operator = dir_operator

    def __call__(self, data: str):
        if os.path.isdir(data):
            return self.dir_operator(data)
        else:
            return self.file_operator(data)


class LoadTorchPickle(DataProcessingOperator):
    def __init__(self, map_location="cpu"):
        self.map_location = map_location
        
    def __call__(self, data):
        return torch.load(data, map_location=self.map_location, weights_only=False)


class ToAbsolutePath(DataProcessingOperator):
    def __init__(self, base_path=""):
        self.base_path = base_path
        
    def __call__(self, data):
        return os.path.join(self.base_path, data)


class LoadAudio(DataProcessingOperator):
    def __init__(self, sr=16000):
        self.sr = sr
    def __call__(self, data: str):
        import librosa
        input_audio, sample_rate = librosa.load(data, sr=self.sr)
        return input_audio


class LoadAudioWithTorchaudio(DataProcessingOperator, FrameSamplerByRateMixin):

    def __init__(self, num_frames=121, time_division_factor=8, time_division_remainder=1, frame_rate=24, fix_frame_rate=True):
        FrameSamplerByRateMixin.__init__(self, num_frames, time_division_factor, time_division_remainder, frame_rate, fix_frame_rate)

    def __call__(self, data: str):
        try:
            reader = self.get_reader(data)
            num_frames = self.get_num_frames(reader)
            duration = num_frames / self.frame_rate
            waveform, sample_rate = torchaudio.load(data)
            target_samples = int(duration * sample_rate)
            current_samples = waveform.shape[-1]
            if current_samples > target_samples:
                waveform = waveform[..., :target_samples]
            elif current_samples < target_samples:
                padding = target_samples - current_samples
                waveform = torch.nn.functional.pad(waveform, (0, padding))
            return waveform, sample_rate
        except:
            warnings.warn(f"Cannot load audio in {data}. The audio will be `None`.")
            return None


class LoadImageSequence(DataProcessingOperator):
    """Load a folder of consecutive images as a video sequence.

    Images are sorted by filename (natural sort) and sampled according to
    num_frames, time_division_factor, and time_division_remainder.
    """
    def __init__(self, num_frames=81, time_division_factor=4, time_division_remainder=1, frame_processor=lambda x: x):
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        self.frame_processor = frame_processor

    def natural_sort_key(self, filename):
        """Natural sort: file_1.png < file_2.png < file_10.png"""
        import re
        return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', filename)]

    def __call__(self, data: str):
        if not os.path.isdir(data):
            raise ValueError(f"LoadImageSequence expects a directory path, got: {data}")

        # List all image files
        image_files = [f for f in os.listdir(data) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        image_files.sort(key=self.natural_sort_key)

        if len(image_files) == 0:
            raise ValueError(f"No image files found in directory: {data}")

        # Determine num_frames (same logic as LoadVideo)
        total_frames = len(image_files)
        num_frames = self.num_frames
        if total_frames < num_frames:
            num_frames = total_frames
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1

        # Sample frames uniformly
        frame_indices = torch.linspace(0, total_frames - 1, num_frames).long().tolist()

        frames = []
        for idx in frame_indices:
            image_path = os.path.join(data, image_files[idx])
            frame = Image.open(image_path).convert("RGB")
            frame = self.frame_processor(frame)
            frames.append(frame)

        return frames


class LoadCameraPoses(DataProcessingOperator):
    """Load camera poses from a file and convert to CameraPoseSequence.

    Supported format:
    - JSON: {"c2ws": [[4x4], ...], "intrinsics": [fx, fy, cx, cy], "original_height": h, "original_width": w}
    """
    def __init__(self, default_intrinsics=None, target_resolution=None):
        """
        Args:
            default_intrinsics: [fx, fy, cx, cy] to use if file doesn't contain intrinsics.
                               If None, defaults to [500.0, 500.0, 416.0, 240.0] (for 832x480).
            target_resolution: (height, width) of the training/inference resolution.
                              When provided and the pose file contains 'original_height' and
                              'original_width', intrinsics are scaled to match the target resolution.
        """
        self.default_intrinsics = default_intrinsics if default_intrinsics is not None else [500.0, 500.0, 416.0, 240.0]
        self.target_resolution = target_resolution

    def __call__(self, data: str):
        from ...pipelines.wan_video import CameraPoseSequence

        orig_h, orig_w = None, None

        if data.endswith('.json'):
            with open(data, 'r') as f:
                pose_data = json.load(f)
            c2ws = torch.tensor(pose_data['c2ws'], dtype=torch.float32)
            intrinsics = torch.tensor(pose_data.get('intrinsics', self.default_intrinsics), dtype=torch.float32)
            orig_h = pose_data.get('original_height')
            orig_w = pose_data.get('original_width')
        else:
            raise ValueError(f"Unsupported camera pose file format: {data}. Use .json")

        # Validate shapes
        if c2ws.dim() != 3 or c2ws.shape[1] != 4 or c2ws.shape[2] != 4:
            raise ValueError(f"c2ws must have shape [num_frames, 4, 4], got {c2ws.shape}")

        if intrinsics.dim() == 1:
            if intrinsics.shape[0] != 4:
                raise ValueError(f"intrinsics must have shape [4] or [num_frames, 4], got {intrinsics.shape}")
        elif intrinsics.dim() == 2:
            if intrinsics.shape[1] != 4:
                raise ValueError(f"intrinsics must have shape [4] or [num_frames, 4], got {intrinsics.shape}")
        else:
            raise ValueError(f"intrinsics must be 1D or 2D, got shape {intrinsics.shape}")

        # Scale intrinsics when resolution changes
        # Must match ImageCropAndResize transformation: resize (uniform scale) + center crop
        if self.target_resolution is not None and orig_h is not None and orig_w is not None:
            tgt_h, tgt_w = self.target_resolution

            # Step 1: Compute resize scale (same as ImageCropAndResize.crop_and_resize)
            scale = max(tgt_w / orig_w, tgt_h / orig_h)
            resized_w = round(orig_w * scale)
            resized_h = round(orig_h * scale)

            # Step 2: Compute center crop offsets
            crop_offset_x = (resized_w - tgt_w) // 2
            crop_offset_y = (resized_h - tgt_h) // 2

            # Step 3: Apply transformation to intrinsics [fx, fy, cx, cy]
            if intrinsics.dim() == 1:
                intrinsics = intrinsics.clone()
                intrinsics[0] *= scale  # fx
                intrinsics[1] *= scale  # fy
                intrinsics[2] = intrinsics[2] * scale - crop_offset_x  # cx
                intrinsics[3] = intrinsics[3] * scale - crop_offset_y  # cy
            elif intrinsics.dim() == 2:
                intrinsics = intrinsics.clone()
                intrinsics[:, 0] *= scale  # fx
                intrinsics[:, 1] *= scale  # fy
                intrinsics[:, 2] = intrinsics[:, 2] * scale - crop_offset_x  # cx
                intrinsics[:, 3] = intrinsics[:, 3] * scale - crop_offset_y  # cy

        return CameraPoseSequence(c2ws=c2ws, intrinsics=intrinsics)
