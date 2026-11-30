import { api } from "/scripts/api.js";
import { app } from "/scripts/app.js";

// Reloads a saved workflow from disk into its open tab, so edits made outside
// the browser show up without closing and reopening the tab. Available as a
// command (Alt+R, File menu) for the active tab and in each tab's right-click
// menu.
const COMMAND_ID = "Charlierz.ReloadWorkflowFromDisk";
const MENU_ITEM_ID = "charlierz-reload-from-disk";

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

// Loading into a tab that is not active also switches to it.
export async function reloadWorkflowFromDisk(
  workflow = app.extensionManager.workflow.activeWorkflow,
) {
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

// The tab menu has no extension hook, so the item is added to its DOM when it
// opens. Tabs render in the order of the store's open workflows.
function workflowForTab(tab) {
  const tabs = [...document.querySelectorAll('[data-testid="workflow-tab"]')];
  const workflow =
    app.extensionManager.workflow.openWorkflows[tabs.indexOf(tab)];
  const label = tab.querySelector(".workflow-label")?.textContent.trim();
  return workflow && workflow.filename === label ? workflow : null;
}

function addTabMenuItem(menu, workflow) {
  if (menu.querySelector(`#${MENU_ITEM_ID}`)) return;
  const items = [...menu.querySelectorAll('[role="menuitem"]')];
  const anchor = items.find((i) => i.getAttribute("aria-label") === "Save As");
  if (!anchor) return;

  const item = anchor.cloneNode(true);
  item.id = MENU_ITEM_ID;
  item.removeAttribute("data-reka-collection-item");
  item.setAttribute("aria-label", "Reload from Disk");
  item.querySelector("i").className = "pi pi-refresh size-4 shrink-0";
  item.querySelector(".truncate").textContent = "Reload from Disk";
  const disabled = workflow.isTemporary;
  if (disabled) {
    item.setAttribute("data-disabled", "");
    item.setAttribute("aria-disabled", "true");
  }
  item.addEventListener("pointerenter", () =>
    item.setAttribute("data-highlighted", ""),
  );
  item.addEventListener("pointerleave", () =>
    item.removeAttribute("data-highlighted"),
  );
  item.addEventListener("click", (event) => {
    event.stopPropagation();
    if (disabled) return;
    menu.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    reloadWorkflowFromDisk(workflow);
  });
  anchor.after(item);
}

function watchTabMenus() {
  let target = null;
  // Any press outside a menu forgets the tab, so other menus are left alone.
  document.addEventListener(
    "pointerdown",
    (event) => {
      if (!event.target.closest?.('[role="menu"]')) target = null;
    },
    true,
  );
  document.addEventListener(
    "contextmenu",
    (event) => {
      const tab = event.target.closest?.('[data-testid="workflow-tab"]');
      target = tab ? workflowForTab(tab) : null;
    },
    true,
  );
  new MutationObserver(() => {
    if (!target) return;
    const menu = document.querySelector('[role="menu"][data-state="open"]');
    if (menu) addTabMenuItem(menu, target);
  }).observe(document.body, { childList: true, subtree: true });
}

app.registerExtension({
  name: "charlierz.ReloadWorkflow",
  commands: [
    {
      id: COMMAND_ID,
      label: "Reload Workflow from Disk",
      icon: "pi pi-refresh",
      function: () => reloadWorkflowFromDisk(),
    },
  ],
  keybindings: [{ combo: { key: "r", alt: true }, commandId: COMMAND_ID }],
  menuCommands: [{ path: ["File"], commands: [COMMAND_ID] }],
  setup: watchTabMenus,
});
