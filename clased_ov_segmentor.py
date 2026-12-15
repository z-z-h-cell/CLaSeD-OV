import torch
from torch import nn
import torch.nn.functional as F
from mmseg.models.segmentors import BaseSegmentor
from mmengine.structures import PixelData
from mmseg.registry import MODELS
from PIL import Image, ImageEnhance
from torchvision import transforms
import cv2
import numpy as np

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


@MODELS.register_module()
class CLaSeDOVSegmentation(BaseSegmentor):
    """
    MMSegmentation wrapper for CLaSeD-OV training-free inference.

    The segmentor keeps SAM 3 completely frozen and exposes configurable controls
    for:
      1) Cross-layer visual feature fusion (`fusion_layers`, `fusion_alpha`, `fusion_weights`);
      2) Prompt-conditioned dual-head decoding (`use_transformer_decoder`, `use_sem_seg`, `use_presence_score`);
      3) Multi-exposure view aggregation (`exposure_factors`, `exposure_agg`);
      4) Laplacian-guided background threshold modulation (`laplacian_lambda`).
    """

    def __init__(self,
                 classname_path,
                 device=torch.device('cuda'),
                 checkpoint_path='weights/sam3/sam3.pt',
                 prob_thd=0.0,
                 bg_idx=0,
                 slide_stride=0,
                 slide_crop=0,
                 confidence_threshold=0.5,
                 use_sem_seg=True,
                 use_presence_score=True,
                 use_transformer_decoder=True,
                 fusion_layers=(23, 31),
                 fusion_alpha=0.8,
                 fusion_weights=None,
                 exposure_factors=(1.0, 1.2, 0.8),
                 exposure_agg='max',
                 laplacian_lambda=0.5,
                 **kwargs):
        super().__init__()

        self.device = device

        # Initialize frozen SAM 3 image model
        model = build_sam3_image_model(
            bpe_path="./sam3/assets/bpe_simple_vocab_16e6.txt.gz",
            checkpoint_path=checkpoint_path,
            device="cuda"
        )
        self.processor = Sam3Processor(
            model, confidence_threshold=confidence_threshold, device=device)
        self.sam3_model = model

        # Configure cross-layer visual feature fusion on the ViT trunk
        self.fusion_layers = tuple(int(i) for i in fusion_layers) if fusion_layers is not None else (31,)
        self.fusion_alpha = float(fusion_alpha)
        self.fusion_weights = (
            tuple(float(w) for w in fusion_weights) if fusion_weights is not None else None
        )
        self._configure_backbone_fusion()

        self.query_words, self.query_idx = get_cls_idx(classname_path)
        self.num_cls = max(self.query_idx) + 1
        self.num_queries = len(self.query_idx)
        self.query_idx = torch.Tensor(self.query_idx).to(torch.int64).to(device)

        self.prob_thd = float(prob_thd)
        self.bg_idx = int(bg_idx)
        self.slide_stride = slide_stride
        self.slide_crop = slide_crop
        self.confidence_threshold = float(confidence_threshold)
        self.use_sem_seg = bool(use_sem_seg)
        self.use_presence_score = bool(use_presence_score)
        self.use_transformer_decoder = bool(use_transformer_decoder)

        # Multi-exposure view aggregation configuration
        if isinstance(exposure_factors, (int, float)):
            exposure_factors = (float(exposure_factors),)
        self.exposure_factors = tuple(float(f) for f in exposure_factors)
        if len(self.exposure_factors) == 0:
            self.exposure_factors = (1.0,)
        if exposure_agg not in ('max', 'mean', 'lse'):
            raise ValueError(
                f"Unsupported exposure_agg='{exposure_agg}'. Expected one of 'max', 'mean', 'lse'."
            )
        self.exposure_agg = exposure_agg

        # Laplacian-guided background threshold modulation coefficient
        self.laplacian_lambda = float(laplacian_lambda)

        # Image preprocessing aligned with Sam3Processor.
        self.resolution = 1008
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((self.resolution, self.resolution)),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def _configure_backbone_fusion(self):
        """Propagate cross-layer fusion hyperparameters to the SAM 3 ViT trunk."""
        configured = False
        for module in self.sam3_model.modules():
            if hasattr(module, 'fusion_layers') and hasattr(module, 'fusion_alpha'):
                module.fusion_layers = self.fusion_layers
                module.fusion_alpha = self.fusion_alpha
                module.fusion_weights = self.fusion_weights
                configured = True
        if not configured:
            raise RuntimeError(
                "Could not locate SAM 3 ViT trunk with cross-layer fusion attributes."
            )

    def _inference_single_view(self, image):
        """Inference on a single PIL image or crop patch."""
        w, h = image.size
        seg_probs = torch.zeros((self.num_queries, h, w), device=self.device)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            inference_state = self.processor.set_image(image)

            for query_idx, query_word in enumerate(self.query_words):
                self.processor.reset_all_prompts(inference_state)
                inference_state = self.processor.set_text_prompt(
                    state=inference_state, prompt=query_word)

                if self.use_transformer_decoder:
                    if inference_state['masks_logits'].shape[0] > 0:
                        inst_len = inference_state['masks_logits'].shape[0]
                        for inst_id in range(inst_len):
                            instance_prob = inference_state['masks_logits'][inst_id].squeeze()
                            instance_score = inference_state['object_score'][inst_id]

                            if instance_prob.shape != (h, w):
                                instance_prob = F.interpolate(
                                    instance_prob.view(1, 1, *instance_prob.shape),
                                    size=(h, w),
                                    mode='bilinear',
                                    align_corners=False
                                ).squeeze()

                            seg_probs[query_idx] = torch.max(
                                seg_probs[query_idx], instance_prob * instance_score)

                if self.use_sem_seg:
                    semantic_prob = inference_state['semantic_mask_logits']
                    if semantic_prob.shape != (h, w):
                        semantic_prob = F.interpolate(
                            semantic_prob,
                            size=(h, w),
                            mode='bilinear',
                            align_corners=False
                        ).squeeze()

                    seg_probs[query_idx] = torch.max(seg_probs[query_idx], semantic_prob)

                if self.use_presence_score:
                    seg_probs[query_idx] = seg_probs[query_idx] * inference_state["presence_score"]

        return seg_probs

    def slide_inference(self, image, stride, crop_size):
        """Inference by sliding-window with overlap using PIL cropping."""
        w_img, h_img = image.size

        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)

        h_stride, w_stride = stride
        h_crop, w_crop = crop_size

        # Initialize accumulators
        preds = torch.zeros((self.num_queries, h_img, w_img), device=self.device)
        count_mat = torch.zeros((1, h_img, w_img), device=self.device)

        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1

        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)

                # Adjust start points to ensure crop size is valid at boundaries
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)

                crop_img = image.crop((x1, y1, x2, y2))
                crop_seg_prob = self._inference_single_view(crop_img)

                preds[:, y1:y2, x1:x2] += crop_seg_prob
                count_mat[:, y1:y2, x1:x2] += 1

        assert (count_mat == 0).sum() == 0, "Error: Sparse sliding window coverage."

        preds = preds / count_mat
        return preds

    def _run_view(self, image):
        if self.slide_crop > 0 and (image.size[0] > self.slide_crop or image.size[1] > self.slide_crop):
            return self.slide_inference(image, self.slide_stride, self.slide_crop)
        return self._inference_single_view(image)

    def _aggregate_views(self, view_responses):
        if len(view_responses) == 1:
            return view_responses[0]
        stacked = torch.stack(view_responses, dim=0)
        if self.exposure_agg == 'max':
            return stacked.max(dim=0)[0]
        if self.exposure_agg == 'mean':
            return stacked.mean(dim=0)
        # LogSumExp smooth approximation (temperature = 1.0)
        return torch.logsumexp(stacked, dim=0)

    def predict(self, inputs, data_samples):
        if data_samples is not None:
            batch_img_metas = [data_sample.metainfo for data_sample in data_samples]
        else:
            batch_img_metas = [
                dict(
                    ori_shape=inputs.shape[2:],
                    img_shape=inputs.shape[2:],
                    pad_shape=inputs.shape[2:],
                    padding_size=[0, 0, 0, 0])
            ] * inputs.shape[0]

        for i, meta in enumerate(batch_img_metas):
            # Load original image to preserve details for SAM 3
            image_path = meta.get('img_path')
            image_ori = Image.open(image_path).convert('RGB')
            ori_shape = meta['ori_shape']

            # Multi-exposure view inference (single view when exposure_factors=(1.0,))
            enhancer = ImageEnhance.Brightness(image_ori) if any(
                abs(f - 1.0) > 1e-6 for f in self.exposure_factors
            ) else None
            view_responses = []
            for factor in self.exposure_factors:
                if abs(factor - 1.0) <= 1e-6:
                    view_img = image_ori
                else:
                    view_img = enhancer.enhance(factor)
                view_responses.append(self._run_view(view_img))

            seg_probs = self._aggregate_views(view_responses)

            # Resize to original shape if necessary
            if seg_probs.shape[-2:] != ori_shape:
                seg_probs = F.interpolate(
                    seg_probs.unsqueeze(0),
                    size=ori_shape,
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)

            # Laplacian-guided background threshold modulation:
            # Equivalently scales non-negative responses by (1 + lambda * E(p)),
            # lowering the effective background threshold tau_eff(p) = tau / (1 + lambda * E(p))
            # near high-frequency structural boundaries while preserving foreground argmax ordering.
            if self.laplacian_lambda > 0.0:
                img_np = np.array(image_ori)
                gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
                laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_64F, ksize=3))
                if laplacian.max() > 0:
                    laplacian = laplacian / laplacian.max()

                edge_map = torch.from_numpy(laplacian).float().to(self.device)
                edge_map = edge_map.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
                edge_map = F.interpolate(
                    edge_map, size=seg_probs.shape[-2:], mode='bilinear', align_corners=False
                ).squeeze(0)  # [1, H, W]

                seg_probs = seg_probs + self.laplacian_lambda * edge_map * torch.abs(seg_probs)

            # Post-processing: merge synonymous queries per class if applicable
            if self.num_cls != self.num_queries:
                seg_probs = seg_probs.unsqueeze(0)
                cls_index = nn.functional.one_hot(self.query_idx)
                cls_index = cls_index.T.view(self.num_cls, len(self.query_idx), 1, 1)
                seg_probs = (seg_probs * cls_index).max(1)[0]

            seg_pred = torch.argmax(seg_probs, dim=0)

            # Apply background probability threshold
            max_vals = seg_probs.max(0)[0]
            seg_pred[max_vals < self.prob_thd] = self.bg_idx

            data_samples[i].set_data({
                'seg_logits': PixelData(**{'data': seg_probs}),
                'pred_sem_seg': PixelData(**{'data': seg_pred.unsqueeze(0)})
            })

        return data_samples

    def _forward(self, data_samples):
        pass

    def inference(self, img, batch_img_metas):
        pass

    def encode_decode(self, inputs, batch_img_metas):
        pass

    def extract_feat(self, inputs):
        pass

    def loss(self, inputs, data_samples):
        pass


def get_cls_idx(path):
    with open(path, 'r') as f:
        name_sets = f.readlines()
    num_cls = len(name_sets)

    class_names, class_indices = [], []
    for idx in range(num_cls):
        names_i = name_sets[idx].split(',')
        names_i = [i.strip() for i in names_i]
        class_names += names_i
        class_indices += [idx for _ in range(len(names_i))]
    class_names = [item.replace('\n', '') for item in class_names]
    return class_names, class_indices
