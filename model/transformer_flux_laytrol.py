# Copyright 2024 Black Forest Labs, The HuggingFace Team and The InstantX Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable
import math

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import FluxTransformer2DLoadersMixin, FromOriginalModelMixin, PeftAdapterMixin
from diffusers.models.attention import FeedForward
from diffusers.models.attention_processor import (
    Attention,
    AttentionProcessor,
    FluxAttnProcessor2_0,
    FluxAttnProcessor2_0_NPU,
    FusedFluxAttnProcessor2_0,
)
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import AdaLayerNormContinuous, AdaLayerNormZero, AdaLayerNormZeroSingle
from diffusers.utils import USE_PEFT_BACKEND, logging, scale_lora_layers, unscale_lora_layers, is_torch_version
from diffusers.utils.import_utils import is_torch_npu_available
from diffusers.utils.torch_utils import maybe_allow_in_graph
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.embeddings import CombinedTimestepGuidanceTextProjEmbeddings, CombinedTimestepTextProjEmbeddings, FluxPosEmbed
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_flux import FluxTransformerBlock, FluxSingleTransformerBlock, FluxTransformer2DModel

from .box_embedder import BoxEmbedder
from .attention_laytrol import FluxAttnProcessorLayout


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

def zero_module(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class LayoutFluxTransformer2DModel(
    FluxTransformer2DModel
):
    """
    The Transformer model introduced in Flux.

    Reference: https://blackforestlabs.ai/announcing-black-forest-labs/

    Args:
        patch_size (`int`, defaults to `1`):
            Patch size to turn the input data into small patches.
        in_channels (`int`, defaults to `64`):
            The number of channels in the input.
        out_channels (`int`, *optional*, defaults to `None`):
            The number of channels in the output. If not specified, it defaults to `in_channels`.
        num_layers (`int`, defaults to `19`):
            The number of layers of dual stream DiT blocks to use.
        num_single_layers (`int`, defaults to `38`):
            The number of layers of single stream DiT blocks to use.
        attention_head_dim (`int`, defaults to `128`):
            The number of dimensions to use for each attention head.
        num_attention_heads (`int`, defaults to `24`):
            The number of attention heads to use.
        joint_attention_dim (`int`, defaults to `4096`):
            The number of dimensions to use for the joint attention (embedding/channel dimension of
            `encoder_hidden_states`).
        pooled_projection_dim (`int`, defaults to `768`):
            The number of dimensions to use for the pooled projection.
        guidance_embeds (`bool`, defaults to `False`):
            Whether to use guidance embeddings for guidance-distilled variant of the model.
        axes_dims_rope (`Tuple[int]`, defaults to `(16, 56, 56)`):
            The dimensions to use for the rotary positional embeddings.
    """

    _supports_gradient_checkpointing = True
    _no_split_modules = ["FluxTransformerBlock", "FluxSingleTransformerBlock"]
    _skip_layerwise_casting_patterns = ["pos_embed", "norm"]

    @register_to_config
    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        out_channels: Optional[int] = None,
        num_layers: int = 19,
        num_single_layers: int = 38,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 4096,
        pooled_projection_dim: int = 768,
        guidance_embeds: bool = False,
        axes_dims_rope: Tuple[int] = (16, 56, 56),
        feature_type="fourier",
        fourier_freqs=512, 
        fusion_type="add",
        control_interval=1,
    ):
        super().__init__(patch_size,
                         in_channels,
                         out_channels,
                         num_layers,
                         num_single_layers,
                        attention_head_dim,
                        num_attention_heads,
                        joint_attention_dim,
                        pooled_projection_dim,
                        guidance_embeds,
                        axes_dims_rope)

        self.control_interval = control_interval
        num_control_layers = math.ceil(num_layers / control_interval)    
        self.layout_control_blocks = nn.ModuleList(
            [
                FluxTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                )
                for _ in range(num_control_layers)
            ]
        )

        self.layout_control_linear_blocks = nn.ModuleList(
            [
                zero_module(nn.Linear(self.inner_dim, self.inner_dim))
                for _ in range(num_control_layers)
            ]
        )

        num_single_control_layers = math.ceil(num_single_layers / control_interval)
        self.single_layout_control_blocks = nn.ModuleList(
            [
                FluxSingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                )
                for _ in range(num_single_control_layers)
            ]
        )

        self.single_layout_control_linear_blocks = nn.ModuleList(
            [
                zero_module(nn.Linear(self.inner_dim, self.inner_dim))
                for _ in range(num_single_control_layers)
            ]
        )

        self.box_embedder = BoxEmbedder(text_dim=self.inner_dim, feature_type=feature_type, fourier_freqs=fourier_freqs, fusion_type=fusion_type)
        # set layout processor, which support add batch rotay embedding
        self.set_attn_processor(FluxAttnProcessorLayout())

    @classmethod
    def from_base_transformer(
            cls,
            transformer,
            feature_type="fourier",
            fourier_freqs=512, 
            fusion_type="add",
            control_interval=1,
            load_transformer_weights=True,
            init_control_weights=True,
    ):
        config = dict(transformer.config)
        config["feature_type"] = feature_type
        config["fourier_freqs"] = fourier_freqs
        config["fusion_type"] = fusion_type
        config["control_interval"] = control_interval

        layout_transformer = cls.from_config(config)
        layout_transformer = layout_transformer.to(dtype=transformer.dtype)

        if load_transformer_weights:
            # initialize base transformer layers
            missing_keys, unexpected_keys = layout_transformer.load_state_dict(transformer.state_dict(), strict=False)
        if init_control_weights:
            # initialize layout control blocks 
            missing_keys, unexpected_keys = layout_transformer.layout_control_blocks.load_state_dict(transformer.transformer_blocks.state_dict(), strict=False)
            # if not len(missing_keys) == 0:
            #     print("initialize control_blocks, miss keys:", missing_keys)   
            # if not len(unexpected_keys) == 0:
            #     print("initialize control_blocks, get unexpected keys:", unexpected_keys)
            # initialize single layout control blocks 
            missing_keys, unexpected_keys = layout_transformer.single_layout_control_blocks.load_state_dict(transformer.single_transformer_blocks.state_dict(), strict=False)
            # if not len(missing_keys) == 0:
            #     print("initialize single_control_blocks, miss keys:", missing_keys)   
            # if not len(unexpected_keys) == 0:
            #     print("initialize single_control_blocks, get unexpected keys:", unexpected_keys)     

        return layout_transformer
    
    def set_attn_processor(self, processor):
        r"""
        Sets the attention processor to use to compute attention.

        Parameters:
            processor (`dict` of `AttentionProcessor` or only `AttentionProcessor`):
                The instantiated processor class or a dictionary of processor classes that will be set as the processor
                for **all** `Attention` layers.

                If `processor` is a dict, the key needs to define the path to the corresponding cross attention
                processor. This is strongly recommended when setting trainable attention processors.

        """
        count = len(self.attn_processors.keys())

        if isinstance(processor, dict) and len(processor) != count:
            raise ValueError(
                f"A dict of processors was passed, but the number of processors {len(processor)} does not match the"
                f" number of attention layers: {count}. Please make sure to pass {count} processor classes."
            )

        def fn_recursive_attn_processor(name: str, module: torch.nn.Module, processor):
            if hasattr(module, "set_processor"):
                if not isinstance(processor, dict):
                    module.set_processor(processor)
                else:
                    module.set_processor(processor.pop(f"{name}.processor"))

            for sub_name, child in module.named_children():
                fn_recursive_attn_processor(f"{name}.{sub_name}", child, processor)

        for name, module in self.named_children():
            fn_recursive_attn_processor(name, module, processor)

    def enable_gradient_checkpointing(self, gradient_checkpointing_func: Optional[Callable] = None) -> None:
        """
        *Set use_reentrant = True to use gradient checkointing in ZeRO 3.*
        Activates gradient checkpointing for the current model (may be referred to as *activation checkpointing* or
        *checkpoint activations* in other frameworks).

        Args:
            gradient_checkpointing_func (`Callable`, *optional*):
                The function to use for gradient checkpointing. If `None`, the default PyTorch checkpointing function
                is used (`torch.utils.checkpoint.checkpoint`).
        """
        if not self._supports_gradient_checkpointing:
            raise ValueError(
                f"{self.__class__.__name__} does not support gradient checkpointing. Please make sure to set the boolean attribute "
                f"`_supports_gradient_checkpointing` to `True` in the class definition."
            )

        if gradient_checkpointing_func is None:

            def _gradient_checkpointing_func(module, *args):
                ckpt_kwargs = {"use_reentrant": True} if is_torch_version(">=", "1.11.0") else {}
                return torch.utils.checkpoint.checkpoint(
                    module.__call__,
                    *args,
                    **ckpt_kwargs,
                )

            gradient_checkpointing_func = _gradient_checkpointing_func

        self._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=gradient_checkpointing_func)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        object_hidden_states: torch.Tensor = None,
        pooled_projections: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_ids: torch.Tensor = None,  # s*d
        txt_ids: torch.Tensor = None,  # s*d
        obj_ids: torch.Tensor = None,  # b*s*d
        box: torch.Tensor = None,
        box_mask: torch.Tensor = None,
        object_token_mask: torch.Tensor = None,
        guidance: torch.Tensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,       
        return_dict: bool = True,
    ) -> Union[torch.Tensor, Transformer2DModelOutput]:
        """
        The [`FluxTransformer2DModel`] forward method.

        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, image_sequence_length, in_channels)`):
                Input `hidden_states`.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, text_sequence_length, joint_attention_dim)`):
                Conditional embeddings (embeddings computed from the input conditions such as prompts) to use.
            pooled_projections (`torch.Tensor` of shape `(batch_size, projection_dim)`): Embeddings projected
                from the embeddings of input conditions.
            timestep ( `torch.LongTensor`):
                Used to indicate denoising step.
            block_controlnet_hidden_states: (`list` of `torch.Tensor`):
                A list of tensors that if specified are added to the residuals of transformer blocks.
            joint_attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.transformer_2d.Transformer2DModelOutput`] instead of a plain
                tuple.

        Returns:
            If `return_dict` is True, an [`~models.transformer_2d.Transformer2DModelOutput`] is returned, otherwise a
            `tuple` where the first element is the sample tensor.
        """

        if joint_attention_kwargs is not None:
            joint_attention_kwargs = joint_attention_kwargs.copy()
            lora_scale = joint_attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if joint_attention_kwargs is not None and joint_attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
                )

        hidden_states = self.x_embedder(hidden_states)

        timestep = timestep.to(hidden_states.dtype) * 1000
        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000
        else:
            guidance = None

        temb = (
            self.time_text_embed(timestep, pooled_projections)
            if guidance is None
            else self.time_text_embed(timestep, guidance, pooled_projections)
        )
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)

        if txt_ids.ndim == 3:
            logger.warning(
                "Passing `txt_ids` 3d torch.Tensor is deprecated."
                "Please remove the batch dimension and pass it as a 2d torch Tensor"
            )
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            logger.warning(
                "Passing `img_ids` 3d torch.Tensor is deprecated."
                "Please remove the batch dimension and pass it as a 2d torch Tensor"
            )
            img_ids = img_ids[0]

        txt_img_ids = torch.cat((txt_ids, img_ids), dim=0)
        txt_img_rotary_emb = self.pos_embed(txt_img_ids)

        # layout
        batch_size = hidden_states.shape[0]
        if box is not None:
            # encode the coordinates of box
            object_hidden_states = self.context_embedder(object_hidden_states)
            layout_hidden_states = self.box_embedder(
                token_embeds=object_hidden_states,
                boxes=box,
                box_mask=box_mask,
                object_token_mask=object_token_mask,
                )  # b * (obj_num*obj_seq) * dim
            obj_ids_batch = obj_ids
            img_ids_batch = img_ids.unsqueeze(0).repeat(batch_size, 1, 1)
            txt_ids_batch = txt_ids.unsqueeze(0).repeat(batch_size, 1, 1)
            obj_img_ids = torch.cat((obj_ids_batch, img_ids_batch), dim=1) # b*s*d
            cos_embeds = []
            sin_embeds = []
            for i in range(batch_size):
                cos_embed, sin_embed = self.pos_embed(obj_img_ids[i])
                cos_embeds.append(cos_embed)
                sin_embeds.append(sin_embed)
            cos_embeds = torch.stack(cos_embeds, dim=0)
            sin_embeds = torch.stack(sin_embeds, dim=0)
            obj_img_rotary_emb = (cos_embeds, sin_embeds)

        # double dit block
        for idx_dit, block in enumerate(self.transformer_blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                encoder_hidden_states, image_hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    txt_img_rotary_emb,
                )

            else:
                encoder_hidden_states, image_hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=temb,
                    image_rotary_emb=txt_img_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            # layout control
            if box is not None:
                idx_ctrl = idx_dit // self.control_interval
                # generate control latents
                if (idx_dit % self.control_interval) == 0:
                    control_block = self.layout_control_blocks[idx_ctrl]
                    control_linear_block = self.layout_control_linear_blocks[idx_ctrl]
                    if torch.is_grad_enabled() and self.gradient_checkpointing:
                        layout_hidden_states, image_hidden_states_2 = self._gradient_checkpointing_func(
                            control_block,
                            hidden_states,
                            layout_hidden_states,
                            temb,
                            obj_img_rotary_emb,
                        )
                    else:
                        layout_hidden_states, image_hidden_states_2 = control_block(
                            hidden_states=hidden_states,
                            encoder_hidden_states=layout_hidden_states,
                            temb=temb,
                            image_rotary_emb=obj_img_rotary_emb,
                            joint_attention_kwargs=joint_attention_kwargs,
                        )
                    image_hidden_states_2 = control_linear_block(image_hidden_states_2)
                hidden_states = image_hidden_states + image_hidden_states_2
            else:
                hidden_states = image_hidden_states

        # merge hidden states
        txt_img_hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        if box is not None:
            obj_img_hidden_states = torch.cat([layout_hidden_states, hidden_states], dim=1)

        # single dit block
        for idx_dit, block in enumerate(self.single_transformer_blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                txt_img_hidden_states = self._gradient_checkpointing_func(
                    block,
                    txt_img_hidden_states,
                    temb,
                    txt_img_rotary_emb,
                )
            else:
                txt_img_hidden_states = block(
                    hidden_states=txt_img_hidden_states,
                    temb=temb,
                    image_rotary_emb=txt_img_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            # layout control
            if box is not None:
                idx_ctrl = idx_dit // self.control_interval
                # generate control latents
                if (idx_dit % self.control_interval) == 0:
                    control_block = self.single_layout_control_blocks[idx_ctrl]
                    control_linear_block = self.single_layout_control_linear_blocks[idx_ctrl]
                    if torch.is_grad_enabled() and self.gradient_checkpointing:
                        obj_img_hidden_states = self._gradient_checkpointing_func(
                            control_block,
                            obj_img_hidden_states,
                            temb,
                            obj_img_rotary_emb,
                        )
                    else:
                        obj_img_hidden_states = control_block(
                            hidden_states=obj_img_hidden_states,
                            temb=temb,
                            image_rotary_emb=obj_img_rotary_emb,
                            joint_attention_kwargs=joint_attention_kwargs,
                        )
                txt_hidden_states = txt_img_hidden_states[:, :encoder_hidden_states.shape[1], ...]
                img_hidden_states_1 = txt_img_hidden_states[:, encoder_hidden_states.shape[1]:, ...]
                obj_hidden_states = obj_img_hidden_states[:, :layout_hidden_states.shape[1], ...]
                img_hidden_states_2 = obj_img_hidden_states[:, layout_hidden_states.shape[1]:, ...]
                img_hidden_states_2 = control_linear_block(img_hidden_states_2)
                img_hidden_states = img_hidden_states_1 + img_hidden_states_2
                txt_img_hidden_states = torch.cat([txt_hidden_states, img_hidden_states], dim=1)
                obj_img_hidden_states = torch.cat([obj_hidden_states, img_hidden_states], dim=1)

        img_hidden_states = txt_img_hidden_states[:, encoder_hidden_states.shape[1] :, ...]
        img_hidden_states = self.norm_out(img_hidden_states, temb)
        output = self.proj_out(img_hidden_states)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)
