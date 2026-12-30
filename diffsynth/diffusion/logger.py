import os, json, glob, shutil, torch
from accelerate import Accelerator


class ModelLogger:
    def __init__(self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x:x, keep_full_state=None):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.num_steps = 0
        # keep_full_state: number of full DeepSpeed-state dirs to retain (rotation depth).
        # None or 0 => do NOT save full state at all; resume falls back to weights-only.
        self.keep_full_state = keep_full_state


    def on_step_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None, **kwargs):
        self.num_steps += 1
        if save_steps is not None and self.num_steps % save_steps == 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
            self.save_full_state(accelerator)


    def on_epoch_end(self, accelerator: Accelerator, model: torch.nn.Module, epoch_id):
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, f"epoch-{epoch_id}.safetensors")
            accelerator.save(state_dict, path, safe_serialization=True)


    def on_training_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
            self.save_full_state(accelerator)


    def save_model(self, accelerator: Accelerator, model: torch.nn.Module, file_name):
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)


    def save_full_state(self, accelerator: Accelerator):
        """Save the complete DeepSpeed training state (model shards + optimizer + scheduler + RNG)
        so training can resume bit-perfectly. Only the latest `keep_full_state` directories are
        retained to bound disk usage (one Zero-2 state is ~8x the bf16 weight size).

        If `keep_full_state` is None or 0, full-state saving is disabled entirely — resume then
        falls back to weights-only from the latest step-N.safetensors.
        """
        if not self.keep_full_state:  # None or 0
            return
        accelerator.wait_for_everyone()
        save_dir = os.path.join(self.output_path, f"full_state_step-{self.num_steps}")
        # All ranks participate in save_state (DeepSpeed writes sharded state per rank).
        accelerator.save_state(save_dir)
        if accelerator.is_main_process:
            # Persist the step counter so resume can restore it.
            with open(os.path.join(save_dir, "training_step.json"), "w") as f:
                json.dump({"num_steps": self.num_steps}, f)
            self._rotate_full_states(keep=self.keep_full_state)
        accelerator.wait_for_everyone()


    def _rotate_full_states(self, keep=1):
        """Delete older full_state_step-* directories, keeping only the newest `keep`."""
        dirs = glob.glob(os.path.join(self.output_path, "full_state_step-*"))
        dirs = [d for d in dirs if os.path.isdir(d)]
        def step_of(d):
            try:
                return int(os.path.basename(d).split("full_state_step-")[-1])
            except ValueError:
                return -1
        dirs = sorted(dirs, key=step_of)
        for d in dirs[:-keep] if keep > 0 else []:
            shutil.rmtree(d, ignore_errors=True)
            print(f"[Resume] Removed old full state: {d}")
