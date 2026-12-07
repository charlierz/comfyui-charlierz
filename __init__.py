from .modules.tag_bootstrap import ensure_generated_tag_data

try:
    ensure_generated_tag_data()
except Exception as e:
    print(f"[comfyui-charlierz] Tag data bootstrap failed: {e}")

from .modules import api
from .modules.video_formats import register_video_formats

register_video_formats()
from .modules.filename_sort import install_natural_sort

install_natural_sort()
from .nodes.MattingUtils import NODE_CLASS_MAPPINGS as MATTING_NCM
from .nodes.MattingUtils import NODE_DISPLAY_NAME_MAPPINGS as MATTING_NDNM
from .nodes.ScaleUtils import NODE_CLASS_MAPPINGS as SCALE_NCM
from .nodes.ScaleUtils import NODE_DISPLAY_NAME_MAPPINGS as SCALE_NDNM
from .nodes.PromptHelper import NODE_CLASS_MAPPINGS as PROMPT_HELPER_NCM
from .nodes.PromptHelper import NODE_DISPLAY_NAME_MAPPINGS as PROMPT_HELPER_NDNM
from .nodes.LlamaCpp import NODE_CLASS_MAPPINGS as LLAMA_CPP_NCM
from .nodes.LlamaCpp import NODE_DISPLAY_NAME_MAPPINGS as LLAMA_CPP_NDNM
from .nodes.TextUtils import NODE_CLASS_MAPPINGS as TEXT_UTILS_NCM
from .nodes.TextUtils import NODE_DISPLAY_NAME_MAPPINGS as TEXT_UTILS_NDNM
from .nodes.WildcardProcessor import NODE_CLASS_MAPPINGS as WILDCARD_NCM
from .nodes.WildcardProcessor import NODE_DISPLAY_NAME_MAPPINGS as WILDCARD_NDNM
from .nodes.WildcardExpander import NODE_CLASS_MAPPINGS as WILDCARD_EXPANDER_NCM
from .nodes.WildcardExpander import NODE_DISPLAY_NAME_MAPPINGS as WILDCARD_EXPANDER_NDNM
from .nodes.PromptFreeze import NODE_CLASS_MAPPINGS as PROMPT_FREEZE_NCM
from .nodes.PromptFreeze import NODE_DISPLAY_NAME_MAPPINGS as PROMPT_FREEZE_NDNM
from .nodes.AnimaDetailerHooks import NODE_CLASS_MAPPINGS as ANIMA_DETAILER_HOOKS_NCM
from .nodes.AnimaDetailerHooks import (
    NODE_DISPLAY_NAME_MAPPINGS as ANIMA_DETAILER_HOOKS_NDNM,
)
from .nodes.GenPipe import NODE_CLASS_MAPPINGS as GEN_PIPE_NCM
from .nodes.GenPipe import NODE_DISPLAY_NAME_MAPPINGS as GEN_PIPE_NDNM
from .nodes.ModelFamily import NODE_CLASS_MAPPINGS as MODEL_FAMILY_NCM
from .nodes.ModelFamily import NODE_DISPLAY_NAME_MAPPINGS as MODEL_FAMILY_NDNM
from .nodes.FluxEditReferences import NODE_CLASS_MAPPINGS as FLUX_EDIT_REFERENCES_NCM
from .nodes.FluxEditReferences import (
    NODE_DISPLAY_NAME_MAPPINGS as FLUX_EDIT_REFERENCES_NDNM,
)
from .nodes.AVLatent import NODE_CLASS_MAPPINGS as AV_LATENT_NCM
from .nodes.AVLatent import NODE_DISPLAY_NAME_MAPPINGS as AV_LATENT_NDNM
from .nodes.LoraStack import NODE_CLASS_MAPPINGS as LORA_STACK_NCM
from .nodes.LoraStack import NODE_DISPLAY_NAME_MAPPINGS as LORA_STACK_NDNM
from .nodes.LoraAdapt import NODE_CLASS_MAPPINGS as LORA_ADAPT_NCM
from .nodes.LoraAdapt import NODE_DISPLAY_NAME_MAPPINGS as LORA_ADAPT_NDNM
from .nodes.H3Outpaint import NODE_CLASS_MAPPINGS as H3_OUTPAINT_NCM
from .nodes.H3Outpaint import NODE_DISPLAY_NAME_MAPPINGS as H3_OUTPAINT_NDNM
from .nodes.H3Stereographic import NODE_CLASS_MAPPINGS as H3_STEREO_NCM
from .nodes.H3Stereographic import NODE_DISPLAY_NAME_MAPPINGS as H3_STEREO_NDNM
from .nodes.H3EdgeWarp import NODE_CLASS_MAPPINGS as H3_EDGE_NCM
from .nodes.H3EdgeWarp import NODE_DISPLAY_NAME_MAPPINGS as H3_EDGE_NDNM
from .nodes.H3VAEOverlap import NODE_CLASS_MAPPINGS as H3_VAE_OVERLAP_NCM
from .nodes.H3VAEOverlap import NODE_DISPLAY_NAME_MAPPINGS as H3_VAE_OVERLAP_NDNM
from .nodes.H3ClipLength import NODE_CLASS_MAPPINGS as H3_CLIP_LENGTH_NCM
from .nodes.H3ClipLength import NODE_DISPLAY_NAME_MAPPINGS as H3_CLIP_LENGTH_NDNM
from .nodes.VideoPreview import NODE_CLASS_MAPPINGS as VIDEO_PREVIEW_NCM
from .nodes.VideoPreview import NODE_DISPLAY_NAME_MAPPINGS as VIDEO_PREVIEW_NDNM
from .nodes.VideoTiles import NODE_CLASS_MAPPINGS as VIDEO_TILES_NCM
from .nodes.VideoTiles import NODE_DISPLAY_NAME_MAPPINGS as VIDEO_TILES_NDNM
from .nodes.RunFilename import NODE_CLASS_MAPPINGS as RUN_FILENAME_NCM
from .nodes.RunFilename import NODE_DISPLAY_NAME_MAPPINGS as RUN_FILENAME_NDNM
from .nodes.OutpaintFromBox import NODE_CLASS_MAPPINGS as OUTPAINT_FROM_BOX_NCM
from .nodes.OutpaintFromBox import (
    NODE_DISPLAY_NAME_MAPPINGS as OUTPAINT_FROM_BOX_NDNM,
)

NODE_CLASS_MAPPINGS = {
    **MATTING_NCM,
    **SCALE_NCM,
    **PROMPT_HELPER_NCM,
    **LLAMA_CPP_NCM,
    **TEXT_UTILS_NCM,
    **WILDCARD_NCM,
    **WILDCARD_EXPANDER_NCM,
    **PROMPT_FREEZE_NCM,
    **ANIMA_DETAILER_HOOKS_NCM,
    **GEN_PIPE_NCM,
    **MODEL_FAMILY_NCM,
    **FLUX_EDIT_REFERENCES_NCM,
    **AV_LATENT_NCM,
    **LORA_STACK_NCM,
    **LORA_ADAPT_NCM,
    **H3_OUTPAINT_NCM,
    **H3_STEREO_NCM,
    **H3_EDGE_NCM,
    **H3_VAE_OVERLAP_NCM,
    **H3_CLIP_LENGTH_NCM,
    **VIDEO_PREVIEW_NCM,
    **VIDEO_TILES_NCM,
    **RUN_FILENAME_NCM,
    **OUTPAINT_FROM_BOX_NCM,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    **MATTING_NDNM,
    **SCALE_NDNM,
    **PROMPT_HELPER_NDNM,
    **LLAMA_CPP_NDNM,
    **TEXT_UTILS_NDNM,
    **WILDCARD_NDNM,
    **WILDCARD_EXPANDER_NDNM,
    **PROMPT_FREEZE_NDNM,
    **ANIMA_DETAILER_HOOKS_NDNM,
    **GEN_PIPE_NDNM,
    **MODEL_FAMILY_NDNM,
    **FLUX_EDIT_REFERENCES_NDNM,
    **AV_LATENT_NDNM,
    **LORA_STACK_NDNM,
    **LORA_ADAPT_NDNM,
    **H3_OUTPAINT_NDNM,
    **H3_STEREO_NDNM,
    **H3_EDGE_NDNM,
    **H3_VAE_OVERLAP_NDNM,
    **H3_CLIP_LENGTH_NDNM,
    **VIDEO_PREVIEW_NDNM,
    **VIDEO_TILES_NDNM,
    **RUN_FILENAME_NDNM,
    **OUTPAINT_FROM_BOX_NDNM,
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
