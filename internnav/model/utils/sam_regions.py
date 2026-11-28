"""Optional frame-aligned SAM ViT-B mask cues for the DualVLN slow planner."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

RISK_LEVELS = ("low", "medium", "high", "unknown")


def frame_key(image):
    rgb = image.convert("RGB")
    header = f"RGB:{rgb.width}x{rgb.height}:".encode("ascii")
    return hashlib.sha256(header + rgb.tobytes()).hexdigest()


def render_regions(rgb, masks):
    """Keep underlying colors and number the boundaries in current image coordinates."""
    result = rgb.copy()
    draw = ImageDraw.Draw(result)
    palette = ("#39D7E2", "#F5C747", "#BD9BFF", "#FF9090")
    for i, mask in enumerate(masks):
        binary = Image.fromarray(mask.astype(np.uint8) * 255)
        eroded = np.asarray(binary.filter(ImageFilter.MinFilter(3))) != 0
        border = Image.fromarray(np.uint8(mask & ~eroded) * 255)
        color = palette[i % len(palette)]
        result.paste(color, (0, 0), border)
        ys, xs = np.nonzero(mask)
        mid = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
        text = str(i + 1)
        x = max(0, min(rgb.width - 12 * len(text), int(xs[mid])))
        y = max(0, min(rgb.height - 14, int(ys[mid])))
        draw.rectangle(draw.textbbox((x, y), text), fill="black")
        draw.text((x, y), text, fill=color)
    return result


class SamRegionGuide:
    def __init__(self, robot, generator=None, archive=None):
        self.robot = robot
        self.generator = generator
        self.archive = archive

    @classmethod
    def configured(cls, settings, device):
        path = getattr(settings, "sam_checkpoint", None)
        archive = getattr(settings, "sam_mask_dir", None)
        if not path and not archive:
            return None
        if path and archive:
            raise ValueError("Choose one SAM mask source.")
        robot = getattr(settings, "sam_robot", None)
        if not robot or not robot.strip():
            raise ValueError("sam_robot must describe the robot and its traversability constraints.")
        if archive:
            archive = Path(archive)
            if not archive.is_dir():
                raise FileNotFoundError(archive)
            return cls(robot, archive=archive)

        from transformers import SamImageProcessor, SamModel
        from transformers.pipelines import MaskGenerationPipeline
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(path)
        model = SamModel.from_pretrained(path, local_files_only=True).eval()
        vision = model.config.vision_config
        if (vision.hidden_size, vision.num_hidden_layers) != (768, 12):
            raise ValueError("Expected a SAM ViT-B vision encoder.")
        processor = SamImageProcessor.from_pretrained(path, local_files_only=True)
        generator = MaskGenerationPipeline(model=model, image_processor=processor, device=device, framework="pt")
        return cls(robot, generator=generator)

    def masks(self, rgb):
        if self.archive is not None:
            key = frame_key(rgb)
            with np.load(self.archive / (key + ".npz"), allow_pickle=False) as data:
                if str(data["rgb_sha256"].item()) != key:
                    raise ValueError("SAM archive belongs to a different RGB frame.")
                masks = data["masks"]
                if masks.dtype != np.bool_ or masks.ndim != 3 or masks.shape[1:] != (rgb.height, rgb.width):
                    raise ValueError("SAM masks must be boolean arrays of shape (N, height, width).")
            return [mask for mask in masks if mask.any()][:8]
        # The installed Transformers pipeline computes one ViT embedding per image,
        # samples point prompts in batches, and applies SAM's stability/IoU filters and NMS.
        # SAM NMS expects matching FP32 box and score tensors.
        with torch.autocast(device_type=self.generator.device.type, enabled=False):
            predictions = self.generator(rgb, points_per_crop=16, points_per_batch=32, crops_n_layers=0)
        order = np.argsort(-np.asarray(predictions["scores"], dtype=float), kind="stable")
        return [np.asarray(predictions["masks"][i], dtype=bool) for i in order[:8]]

    @torch.inference_mode()
    def assess(self, rgb, model, processor, instruction):
        rgb = rgb.convert("RGB")
        masks = self.masks(rgb)
        if not masks:
            return rgb, "SAM supplied no candidate regions for this view. Traversability is unknown.", {}, None
        marked = render_regions(rgb, masks)
        ids = [str(i + 1) for i in range(len(masks))]
        letters = "ABCD"
        choices = [processor.tokenizer.encode(x, add_special_tokens=False) for x in letters]
        if any(len(ids_) != 1 for ids_ in choices) or len({x[0] for x in choices}) != 4:
            raise ValueError("The risk codes A/B/C/D must be distinct single tokenizer tokens.")
        tokens = [x[0] for x in choices]
        question = (
            f"Robot and constraints: {self.robot}. Route: {instruction}. "
            f"Rate the traversal risk for numbered regions {', '.join(ids)} in this image. "
            "A = low, B = medium, C = high, D = unknown (including insufficient evidence). "
            f"Output exactly {len(ids)} letters, one per region in ascending order, without spaces."
        )
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = processor(text=[text], images=[marked], return_tensors="pt").to(model.device)
        features = model.visual(batch.pixel_values.to(model.visual.dtype), grid_thw=batch.image_grid_thw)
        same_view = (batch.pixel_values, batch.image_grid_thw, features)
        answer = model.generate(**batch, visual_memory_embeds=features, do_sample=False, use_cache=True, max_new_tokens=len(ids),
                                prefix_allowed_tokens_fn=lambda batch_id, input_ids: tokens,
                                return_dict_in_generate=False)
        response = answer[0, batch.input_ids.shape[-1]:].tolist()
        if len(response) != len(ids) or any(x not in tokens for x in response):
            raise RuntimeError("Incomplete constrained risk prediction")
        risks = {rid: RISK_LEVELS[tokens.index(code)] for rid, code in zip(ids, response)}
        cue = ("The numbered regions in the current image have estimated traversal risks for " + self.robot +
               ": " + ", ".join(f"{k}={risks[k]}" for k in ids) +
               ". Unmarked areas are unassessed. Consider these estimates when choosing the next navigation action.")
        return marked, cue, risks, same_view


def add_sam_arguments(parser):
    parser.add_argument("--sam_checkpoint", help="Existing local SAM ViT-B snapshot directory")
    parser.add_argument("--sam_mask_dir", help="Use frame-keyed precomputed boolean mask archives")
    parser.add_argument("--sam_robot", help="Robot description including clearance and mobility constraints")
