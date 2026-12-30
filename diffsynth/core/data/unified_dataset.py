from .operators import *
import torch, json, pandas
import re
import random
from collections import defaultdict
from driverom.preprocess.parquet_io import read_parquet_sample


class UnifiedDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_path=None, metadata_path=None,
        repeat=1,
        data_file_keys=tuple(),
        main_data_operator=lambda x: x,
        special_operator_map=None,
        max_data_items=None,
    ):
        self.base_path = base_path
        self.metadata_path = metadata_path
        self.repeat = repeat
        self.data_file_keys = data_file_keys
        self.main_data_operator = main_data_operator
        self.cached_data_operator = LoadTorchPickle()
        self.special_operator_map = {} if special_operator_map is None else special_operator_map
        self.max_data_items = max_data_items
        self.data = []
        self.cached_data = []
        self.load_from_cache = metadata_path is None
        self.load_metadata(metadata_path)
    
    @staticmethod
    def default_image_operator(
        base_path="",
        max_pixels=1920*1080, height=None, width=None,
        height_division_factor=16, width_division_factor=16,
    ):
        return RouteByType(operator_map=[
            (str, ToAbsolutePath(base_path) >> LoadImage() >> ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor)),
            (list, SequencialProcess(ToAbsolutePath(base_path) >> LoadImage() >> ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor))),
        ])
    
    @staticmethod
    def default_video_operator(
        base_path="",
        max_pixels=1920*1080, height=None, width=None,
        height_division_factor=16, width_division_factor=16,
        num_frames=81, time_division_factor=4, time_division_remainder=1,
        frame_rate=24, fix_frame_rate=False,
    ):
        return RouteByType(operator_map=[
            (str, ToAbsolutePath(base_path) >> RouteByPathType(
                # For files: route by extension
                file_operator=RouteByExtensionName(operator_map=[
                    (("jpg", "jpeg", "png", "webp"), LoadImage() >> ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor) >> ToList()),
                    (("gif",), LoadGIF(
                        num_frames, time_division_factor, time_division_remainder,
                        frame_processor=ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor),
                    )),
                    (("mp4", "avi", "mov", "wmv", "mkv", "flv", "webm"), LoadVideo(
                        num_frames, time_division_factor, time_division_remainder,
                        frame_processor=ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor),
                        frame_rate=frame_rate, fix_frame_rate=fix_frame_rate,
                    )),
                ]),
                # For directories: load as image sequence
                dir_operator=LoadImageSequence(
                    num_frames, time_division_factor, time_division_remainder,
                    frame_processor=ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor),
                )
            )),
        ])
        
    def search_for_cached_data_files(self, path):
        for file_name in os.listdir(path):
            subpath = os.path.join(path, file_name)
            if os.path.isdir(subpath):
                self.search_for_cached_data_files(subpath)
            elif subpath.endswith(".pth"):
                self.cached_data.append(subpath)
    
    def load_metadata(self, metadata_path):
        if metadata_path is None:
            print("No metadata_path. Searching for cached data files.")
            self.search_for_cached_data_files(self.base_path)
            print(f"{len(self.cached_data)} cached data files found.")
        elif metadata_path.endswith(".json"):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            self.data = metadata
        elif metadata_path.endswith(".jsonl"):
            metadata = []
            with open(metadata_path, 'r') as f:
                for line in f:
                    metadata.append(json.loads(line.strip()))
            self.data = metadata
        else:
            metadata = pandas.read_csv(metadata_path)
            self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]

    def __getitem__(self, data_id):
        if self.load_from_cache:
            data = self.cached_data[data_id % len(self.cached_data)]
            data = self.cached_data_operator(data)
        else:
            data = self.data[data_id % len(self.data)].copy()
            for key in self.data_file_keys:
                if key in data:
                    if key in self.special_operator_map:
                        data[key] = self.special_operator_map[key](data[key])
                    elif key in self.data_file_keys:
                        data[key] = self.main_data_operator(data[key])
        return data

    def __len__(self):
        if self.max_data_items is not None:
            return self.max_data_items
        elif self.load_from_cache:
            return len(self.cached_data) * self.repeat
        else:
            return len(self.data) * self.repeat


class PairedUnifiedDataset(UnifiedDataset):
    """Dataset that pairs clips from the same scene for training.

    Each __getitem__ returns the target clip's data plus a context clip
    (a different clip from the same scene), with keys prefixed by "context_".
    """

    SCENE_ID_PATTERNS = {
        "argoverse2": (r"_seg\d+$", ""),
        "waymo": (r"_clip\d+$", ""),
        "nuscenes": (r"_clip\d+$", ""),
        "physical_ai_av_10hz": (r"_seg\d+$", ""),
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._build_scene_index()

    @staticmethod
    def _extract_scene_id(video_path):
        basename = video_path.split("/")[-1]
        for dataset_key, (pattern, repl) in PairedUnifiedDataset.SCENE_ID_PATTERNS.items():
            if dataset_key in video_path:
                return re.sub(pattern, repl, basename)
        return basename

    def _build_scene_index(self):
        self.scene_to_indices = defaultdict(list)
        for i, row in enumerate(self.data):
            scene_id = self._extract_scene_id(row["video"])
            self.scene_to_indices[scene_id].append(i)
        self._index_scene_ids = [
            self._extract_scene_id(row["video"]) for row in self.data
        ]

    def __getitem__(self, data_id):
        real_id = data_id % len(self.data)
        target_data = super().__getitem__(data_id)

        scene_id = self._index_scene_ids[real_id]
        candidates = [i for i in self.scene_to_indices[scene_id] if i != real_id]
        if not candidates:
            candidates = [real_id]
        context_id = random.choice(candidates)
        context_data = super().__getitem__(context_id)

        target_data["context_video"] = context_data.get("video")
        target_data["context_camera_poses"] = context_data.get("camera_poses")
        return target_data


class ParquetPairedUnifiedDataset(PairedUnifiedDataset):
    """Load per-sample parquet caches.

    Design notes:
    - The cache index is a csv/json in the SAME row order as the raw metadata
      used at preprocess time (one parquet per raw row). Scene-id pairing is
      derived from the raw video paths in the index, matching the raw path
      case, so cache-vs-raw runs pair identically.
    - Camera control is intentionally computed at load time (on GPU, in 
      `WanVideoUnit_CameraControl`), not at preprocess time, so the pose 
      representation can change without regenerating the cache.
    """

    def __init__(
        self,
        cache_index_path,
        num_frames=81,
        height=480,
        width=832,
        repeat=1,
        max_data_items=None,
        suffix_dropout_prob=0.0,
        anchor_embedding_path=None,
    ):
        # Bypass UnifiedDataset.__init__ (which expects raw metadata) and drive
        # a Dataset directly off the parquet cache index.
        torch.utils.data.Dataset.__init__(self)
        self.repeat = repeat
        self.max_data_items = max_data_items
        self.load_from_cache = True
        self.num_frames = num_frames
        self.height = height
        self.width = width
        # Suffix dropout: with this probability, replace the cached full-prompt
        # text embedding with the precomputed anchor-only embedding (the text
        # encoder is pruned in cache-based training).
        self.suffix_dropout_prob = suffix_dropout_prob
        self.anchor_prompt = None
        self.anchor_text_embedding = None
        if suffix_dropout_prob > 0:
            if anchor_embedding_path is None:
                raise ValueError(
                    "suffix_dropout_prob > 0 requires anchor_embedding_path. "
                    "Generate it with: python -m driverom.preprocess.encode_prompt"
                )
            payload = torch.load(anchor_embedding_path, map_location="cpu")
            self.anchor_prompt = payload["prompt"]
            self.anchor_text_embedding = payload["text_embedding"]
        self._load_index(cache_index_path)
        self._build_scene_index()

    def _load_index(self, path):
        if path.endswith(".json"):
            with open(path) as f:
                self.data = json.load(f)
        elif path.endswith(".jsonl"):
            self.data = [json.loads(l) for l in open(path)]
        else:
            df = pandas.read_csv(path)
            self.data = [df.iloc[i].to_dict() for i in range(len(df))]
        for row in self.data:
            if "video" not in row or "parquet" not in row:
                raise ValueError(
                    f"cache index rows must have 'video' and 'parquet' columns, got: {list(row)}"
                )

    def __len__(self):
        if self.max_data_items is not None:
            return self.max_data_items
        return len(self.data) * self.repeat

    def _load_parquet(self, idx):
        return read_parquet_sample(self.data[idx]["parquet"])

    def __getitem__(self, data_id):
        real_id = data_id % len(self.data)
        target = self._load_parquet(real_id)

        scene_id = self._index_scene_ids[real_id]
        candidates = [i for i in self.scene_to_indices[scene_id] if i != real_id]
        if not candidates:
            candidates = [real_id]
        context = self._load_parquet(random.choice(candidates))

        tgt_lat = target["input_latents"]
        ctx_lat = context["input_latents"]
        ctx_len = ctx_lat.shape[2]
        first_frame = (target["first_frame_latents"]
                       if target["first_frame_latents"] is not None
                       else tgt_lat[:, :, 0:1])

        # Match ContextVideoEmbedder(training=True) output: prepend context on
        # the time axis of input_latents.
        input_latents = torch.cat([ctx_lat, tgt_lat], dim=2)
        noise = torch.randn_like(input_latents)

        # Raw fp16 camera poses.
        camera_poses = {"c2ws": target["c2ws"], "intrinsics": target["intrinsics"]}
        context_camera_poses = {"c2ws": context["c2ws"], "intrinsics": context["intrinsics"]}

        inputs_shared = {
            "input_latents": input_latents,
            "first_frame_latents": first_frame,
            "context_latent_length": ctx_len,
            "camera_poses": camera_poses,
            "context_camera_poses": context_camera_poses,
            "noise": noise,
            "latents": noise,
            "height": self.height,
            "width": self.width,
            "num_frames": self.num_frames,
            "cfg_scale": 1,
            "tiled": False,
            "tile_size": (34, 34),
            "tile_stride": (18, 16),
            "cfg_merge": False,
            "use_gradient_checkpointing": True,
            "use_gradient_checkpointing_offload": False,
            "fuse_vae_embedding_in_latents": False,
            # Set to None so pass-through units (VAE/image/context) early-exit.
            "input_video": None,
            "context_video": None,
            "input_image": None,
        }
        if self.suffix_dropout_prob > 0 and random.random() < self.suffix_dropout_prob:
            inputs_posi = {"prompt": self.anchor_prompt, "context": self.anchor_text_embedding.clone()}
        else:
            inputs_posi = {"prompt": target["prompt"], "context": target["text_embedding"]}
        inputs_nega = {"prompt": ""}
        return inputs_shared, inputs_posi, inputs_nega
