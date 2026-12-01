// Video Preview (in memory): plays the node's MP4 from RAM (/charlierz/video_preview/<id>), muted until hovered.
import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const NODE = "CharlierzVideoPreview";

function fitHeight(node) {
  node.setSize([node.size[0], node.computeSize([node.size[0], node.size[1]])[1]]);
  app.graph.setDirtyCanvas(true, true);
}

// Hide the widget, not just the <video>: a visible DOM widget with no height gets a
// negative CSS height, falls back to h-full (100vh on a fixed element) and blocks the canvas.
function setVideoVisible(node, widget, video, visible) {
  video.hidden = !visible;
  widget.hidden = !visible;
  fitHeight(node);
}

app.registerExtension({
  name: "charlierz.videoPreview",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      const node = this;
      const video = document.createElement("video");
      Object.assign(video, { loop: true, muted: true, autoplay: true, playsInline: true, controls: false });
      video.style.width = "100%";
      video.hidden = true;
      const widget = this.addDOMWidget("video", "charlierz_video", video, { serialize: false, hideOnZoom: false });
      widget.hidden = true;
      widget.computeSize = function (width) {
        const ar = this.aspectRatio || 16 / 9;
        return [width, Math.max((node.size[0] - 20) / ar, 0) + 20];
      };
      video.addEventListener("loadedmetadata", () => {
        widget.aspectRatio = video.videoWidth / video.videoHeight;
        setVideoVisible(node, widget, video, true);
      });
      video.addEventListener("error", () => {
        // e.g. the server restarted and the preview is gone from RAM
        setVideoVisible(node, widget, video, false);
      });
      video.onmouseenter = () => { video.muted = false; };
      video.onmouseleave = () => { video.muted = true; };
      // Let canvas gestures (drag, zoom, context menu) pass through the video element.
      for (const [type, handler] of [
        ["pointerdown", "_mousedown_callback"], ["pointermove", "_mousemove_callback"],
        ["pointerup", "_mouseup_callback"], ["contextmenu", "_mousedown_callback"],
        ["mousewheel", "_mousewheel_callback"],
      ]) {
        video.addEventListener(type, (e) => { e.preventDefault(); return app.canvas[handler]?.(e); }, true);
      }
      this.charlierzVideo = video;
      return r;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const id = message?.charlierz_video?.[0]?.id;
      if (id && this.charlierzVideo) {
        this.charlierzVideo.src = api.apiURL(`/charlierz/video_preview/${id}`);
        this.charlierzVideo.play().catch(() => {});
      }
    };
  },
});
