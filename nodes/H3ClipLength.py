import re

FPS = 24
CYCLE = 17  # frames per H3 latent step group; valid lengths are 17n + 5
CHAIN_HEAD = 22  # frames Motion Context carries over and Trim cuts at context_length 22
MAX_FRAMES = 362  # 15.08 s

LENGTHS = list(range(CYCLE * 2 + 5, MAX_FRAMES + 1, CYCLE))  # 39 .. 362


def label(frames):
    return f"{frames / FPS:.2f} s ({frames} f, {(frames - CHAIN_HEAD) / FPS:.2f} s chained)"


LABELS = [label(f) for f in LENGTHS]
DEFAULT = label(124)


def frames_of(choice):
    """Frame count from a dropdown label; reads the "(N f" part so older labels still load."""
    match = re.search(r"\((\d+) f\b", choice)
    if not match:
        raise ValueError(f"H3 Clip Length: can't read a frame count from {choice!r}.")
    frames = int(match.group(1))
    if frames % CYCLE != 5:
        raise ValueError(f"H3 Clip Length: {frames} frames is not 17n + 5.")
    return frames


class H3ClipLength:
    CATEGORY = "charlierz/h3"
    RETURN_TYPES = ("INT", "FLOAT")
    RETURN_NAMES = ("length", "seconds")
    FUNCTION = "pick"
    DESCRIPTION = (
        "Pick an H3 clip length at 24 fps. Lists only lengths H3 renders (17n + 5 frames). "
        "'chained' is what a continued clip delivers after Motion Context's 22-frame head "
        "is trimmed; Geiru drop would cut 17 more."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"duration": (LABELS, {"default": DEFAULT})}}

    @classmethod
    def VALIDATE_INPUTS(cls, duration):
        try:
            frames_of(duration)
        except ValueError as e:
            return str(e)
        return True

    def pick(self, duration):
        frames = frames_of(duration)
        return (frames, frames / FPS)


NODE_CLASS_MAPPINGS = {
    "CharlierzH3ClipLength": H3ClipLength,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CharlierzH3ClipLength": "H3 Clip Length",
}
