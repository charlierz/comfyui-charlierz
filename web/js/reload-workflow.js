import { api } from "/scripts/api.js";
import { app } from "/scripts/app.js";

// Reloads the active saved workflow from disk into its open tab, so edits made
// outside the browser show up without closing and reopening the tab.
const COMMAND_ID = "Charlierz.ReloadWorkflowFromDisk";

function toast(severity, summary, detail) {
  app.extensionManager.toast.add({ severity, summary, detail, life: 4000 });
}

async function confirmDiscard(workflow) {
  const dialog = app.extensionManager.dialog;
  const message =
    "This tab has unsaved changes. Discard them and load the saved file?";
  if (dialog?.confirm) {
    return (
      (await dialog.confirm({
        title: "Reload workflow from disk",
        message,
        type: "default",
        itemList: [workflow.path],
      })) === true
    );
  }
  return window.confirm(message);
}

export async function reloadWorkflowFromDisk() {
  const workflow = app.extensionManager.workflow.activeWorkflow;
  if (!workflow || workflow.isTemporary) {
    toast("info", "Nothing to reload", "This tab has not been saved to a file.");
    return false;
  }
  if (workflow.isModified && !(await confirmDiscard(workflow))) return false;

  try {
    const response = await api.getUserData(workflow.path);
    if (response.status !== 200) {
      throw new Error(`${response.status} ${response.statusText}`);
    }
    const content = await response.text();
    const data = JSON.parse(content);
    // Load into the same tab first: loading deactivates the tab's change
    // tracker, which captures the old canvas into it.
    await app.loadGraphData(data, true, true, workflow);
    // Then make the loaded graph the saved baseline. Capture it from the
    // canvas, since loading normalizes the file's JSON.
    workflow.content = content;
    workflow.originalContent = content;
    const tracker = workflow.changeTracker;
    if (tracker) {
      tracker.captureCanvasState();
      tracker.reset();
    }
    workflow.isModified = false;
  } catch (error) {
    toast("error", "Reload failed", String(error?.message ?? error));
    return false;
  }
  toast("success", "Workflow reloaded", workflow.path);
  return true;
}

app.registerExtension({
  name: "charlierz.ReloadWorkflow",
  commands: [
    {
      id: COMMAND_ID,
      label: "Reload Workflow from Disk",
      icon: "pi pi-refresh",
      function: reloadWorkflowFromDisk,
    },
  ],
  keybindings: [{ combo: { key: "r", alt: true }, commandId: COMMAND_ID }],
  menuCommands: [{ path: ["Workflow"], commands: [COMMAND_ID] }],
});
