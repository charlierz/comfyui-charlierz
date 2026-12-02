// Load workflows from dropped or opened .mkv files.
// VHS Video Combine writes PROMPT/WORKFLOW Matroska tags, but the frontend only reads them
// from video/webm, and VHS's own handler looks for a legacy COMMENT tag. WebM is Matroska,
// so hand .mkv files with metadata to the native loader as WebM.
import { app } from "/scripts/app.js";

function isMkv(file) {
  return file?.type === "video/x-matroska" || /\.mkv$/i.test(file?.name ?? "");
}

app.registerExtension({
  name: "charlierz.mkvWorkflow",
  // Wrap in setup, after other extensions (VHS, Manager) wrap at import time, so this runs first
  // and VHS does not read whole lossless files into memory.
  setup() {
    const handleFile = app.handleFile;
    app.handleFile = async function (file, ...args) {
      const readWebm = window.comfyAPI?.ebml?.getFromWebmFile;
      if (isMkv(file) && readWebm) {
        const { workflow, prompt } = (await readWebm(file)) ?? {};
        if (workflow || prompt) {
          file = new File([file], file.name, { type: "video/webm", lastModified: file.lastModified });
        }
      }
      return handleFile.call(this, file, ...args);
    };
  },
});
