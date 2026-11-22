from ..modules import video_tiles


class CharlierzVideoTileSplit:
    """Cuts frames into a grid of padded tiles, output as a list so the nodes after it run once per tile."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "grid": ("INT", {"default": 2, "min": 1, "max": 8, "tooltip": "Tiles per axis."}),
                "padding": (
                    "INT",
                    {"default": 64, "min": 0, "max": 512, "step": 16, "tooltip": "Context added around each tile, as in Ultimate SD Upscale."},
                ),
            },
            "optional": {
                "paired": (
                    "IMAGE",
                    {"tooltip": "The same video at another resolution (e.g. the source of an upscale); cut into the same regions."},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "CHARLIERZ_TILE_PLAN")
    RETURN_NAMES = ("tiles", "paired_tiles", "plan")
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = "split"
    CATEGORY = "charlierz/video"
    DESCRIPTION = (
        "Crop sizes round up to a multiple of 32 and origins snap to 16 px. "
        "Blend Video Tiles puts the processed tiles back together."
    )

    def split(self, images, grid, padding, paired=None):
        plan = video_tiles.plan_tiles(images.shape[2], images.shape[1], grid, padding)
        tiles = video_tiles.split(images, plan)
        paired_tiles = video_tiles.split_paired(paired, plan) if paired is not None else []
        return (tiles, paired_tiles, plan)


class CharlierzVideoTileBlend:
    """Reassembles processed tiles, crossfading only in a narrow band at each seam."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "tiles": ("IMAGE",),
                "plan": ("CHARLIERZ_TILE_PLAN",),
                "feather": (
                    "INT",
                    {"default": 32, "min": 1, "max": 512, "tooltip": "Width of the linear crossfade centred on each seam."},
                ),
            }
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "blend"
    CATEGORY = "charlierz/video"

    def blend(self, tiles, plan, feather):
        return (video_tiles.blend(tiles, plan[0], feather[0]),)


NODE_CLASS_MAPPINGS = {
    "CharlierzVideoTileSplit": CharlierzVideoTileSplit,
    "CharlierzVideoTileBlend": CharlierzVideoTileBlend,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CharlierzVideoTileSplit": "Split Video Into Tiles",
    "CharlierzVideoTileBlend": "Blend Video Tiles",
}
