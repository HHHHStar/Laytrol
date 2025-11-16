import torch
from torch import nn
from diffusers.models.modeling_utils import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import PeftAdapterMixin

def zero_module(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module

def get_fourier_embeds_from_boundingbox(embed_dim, box):
    """
    Args:
        embed_dim: int
        box: a 3-D tensor [B x N x 4] representing the bounding boxes
    Returns:
        [B x N x embed_dim*8] tensor of positional embeddings
    """

    batch_size, num_boxes = box.shape[:2]

    emb = 100 ** (torch.arange(embed_dim) / embed_dim)
    emb = emb[None, None, None].to(device=box.device, dtype=box.dtype)
    emb = emb * box.unsqueeze(-1)

    emb = torch.stack((emb.sin(), emb.cos()), dim=-1)
    emb = emb.permute(0, 1, 3, 4, 2).reshape(batch_size, num_boxes, embed_dim * 2 * 4)

    return emb

class BoxEmbedder(ModelMixin, ConfigMixin, PeftAdapterMixin):

    @register_to_config
    def __init__(self, text_dim, feature_type="fourier", fourier_freqs=64, fusion_type="concat"):
        super().__init__()
        self.text_dim = text_dim
        self.feature_type = feature_type
        self.fourier_freqs = fourier_freqs
        self.fusion_type = fusion_type

        assert fusion_type in ["concat", "gate_product", "add"], f"Invalid fusion_type: '{fusion_type}'. Expected 'concat', 'gate_product' or 'add'."

        if feature_type == "length":
            self.position_dim = 4  # 2: sin/cos, 4: xyxy
        elif feature_type == "fourier":
            self.position_dim = fourier_freqs * 2 * 4  # 2: sin/cos, 4: xyxy
        else:
            raise ValueError(f"Invalid feature_type: '{feature_type}'. Expected 'length' or 'fourier'.")

        if isinstance(text_dim, tuple):
            text_dim = text_dim[-1]

        if self.fusion_type == "add" or self.fusion_type == "gate_product":
            self.linears = nn.Sequential(
                nn.Linear(self.position_dim, self.text_dim),
                nn.SiLU(),
                nn.Linear(self.text_dim, self.text_dim),
                nn.SiLU(),
                zero_module(nn.Linear(self.text_dim, self.text_dim)),
            )
        else:
            self.text_linear = nn.Linear(self.text_dim, self.text_dim)
            self.box_linear = nn.Linear(self.position_dim, self.position_dim)
            self.linear_final = nn.Sequential(
                nn.Linear(self.text_dim+self.position_dim, self.text_dim),
                nn.SiLU(),
                nn.Linear(self.text_dim, self.text_dim),
            )
            
        self.null_position_embeds = torch.nn.Parameter(torch.zeros([self.position_dim]))
        self.null_token_embeds = torch.nn.Parameter(torch.zeros([self.text_dim]))
        

    def forward(
        self,
        token_embeds, # B*N*len*dim
        boxes,  # B*N*4
        box_mask = None,
        object_token_mask = None,
    ):
        if boxes.dim() == 2:
            boxes = boxes.unsqueeze(0)
        if self.feature_type == "fourier":
            # embedding position (it may includes padding as placeholder)
            box_embeds = get_fourier_embeds_from_boundingbox(self.fourier_freqs, boxes)  # B*N*4 -> B*N*C        
        else:
            box_embeds = boxes

        # replace padding with learnable null embedding
        if not box_mask == None: 
            null_embeds = self.null_position_embeds.view(1, 1, -1)
            box_mask = box_mask.unsqueeze(-1)
            box_embeds = box_embeds * box_mask + null_embeds * (1 - box_mask)
        
        if not object_token_mask == None: 
            null_embeds = self.null_token_embeds.view(1, 1, 1, -1)
            object_token_mask = object_token_mask.unsqueeze(-1)
            token_embeds = token_embeds * object_token_mask + null_embeds * (1 - object_token_mask)

        fuse_embeds = self.fuse_token_with_box_embeds(token_embeds, box_embeds)
        fuse_embeds = fuse_embeds.flatten(start_dim=1, end_dim=2)
        
        return fuse_embeds
    
    def fuse_token_with_box_embeds(
            self,
            token_embeds, # b * n * seq_len * dim
            box_embeds    # b * n * dim
    ):
        if self.fusion_type == "concat":
            box_embeds = self.box_linear(box_embeds)
            token_embeds = self.text_linear(token_embeds)
            box_embeds = box_embeds.unsqueeze(-2)
            box_embeds = box_embeds.repeat(1, 1, token_embeds.shape[-2], 1)
            fuse_embeds = torch.cat([box_embeds, token_embeds], dim=-1)
            fuse_embeds = self.linear_final(fuse_embeds)
            return fuse_embeds
        elif self.fusion_type == "gate_product":
            box_embeds = self.linears(box_embeds)
            box_embeds = box_embeds.unsqueeze(-2)  
            box_embeds = 1 + box_embeds  # init from 0 to 1
            return token_embeds * box_embeds
        else:
            box_embeds = self.linears(box_embeds)
            box_embeds = box_embeds.unsqueeze(-2)  # init 0
            return token_embeds + box_embeds