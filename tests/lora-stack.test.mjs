import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(
  new URL("../web/js/lora-stack.js", import.meta.url),
  "utf8",
);
let extension;
let availableLoras = [];
let lastMenuItems = null;
vm.runInNewContext(
  source.replace('import { app } from "/scripts/app.js";', ""),
  {
    app: {
      registerExtension(value) {
        extension = value;
      },
    },
    console: { ...console, info() {} },
    LiteGraph: {
      ContextMenu: class {
        constructor(items) {
          lastMenuItems = items;
        }
      },
    },
    fetch: async () => ({
      json: async () => ({
        LoraLoader: { input: { required: { lora_name: [availableLoras] } } },
      }),
    }),
  },
);

// Model the frontend's configure/serialiseWidgetValues and registerWidget contracts:
// serialization uses widget.serialize; re-registering a name preserves its value.
class StackNode {
  constructor() {
    this.widgets = [];
    this.properties = {};
    this.widgetStore = new Map();
    this.onNodeCreated();
  }

  addCustomWidget(widget) {
    if (this.widgetStore.has(widget.name)) {
      widget.value = this.widgetStore.get(widget.name).value;
    }
    this.widgetStore.set(widget.name, widget);
    this.widgets.push(widget);
    return widget;
  }

  configure(info) {
    let index = 0;
    for (const widget of this.widgets) {
      if (widget.serialize === false) continue;
      if (index < info.widgets_values.length)
        widget.value = info.widgets_values[index];
      index++;
    }
  }

  serialize() {
    return structuredClone({
      widgets_values: this.widgets
        .filter((widget) => widget.serialize !== false)
        .map((widget) => widget.value),
    });
  }

  setDirtyCanvas() {}

  computeSize() {
    return [360, 100];
  }
}

extension.beforeRegisterNodeDef(StackNode, { name: "CharlierzPowerLoraStack" });

const rows = ["a", "b", "c", "d", "e"].map((name, index) => ({
  on: index !== 1,
  lora: `${name}.safetensors`,
  strength: index * 0.25,
  strengthTwo: index === 2 ? -0.5 : null,
}));

function savedRows(node) {
  return node
    .serialize()
    .widgets_values.filter(
      (value) => value && typeof value === "object" && "lora" in value,
    );
}

test("loading and saving legacy workflows does not duplicate LoRAs", () => {
  let info = { widgets_values: [null, null, ...rows] };
  for (let cycle = 0; cycle < 5; cycle++) {
    const node = new StackNode();
    node.configure(info);
    assert.deepEqual(savedRows(node), rows);
    info = node.serialize();
  }
});

test("reconfiguring an existing stack preserves rows and excludes UI widgets", () => {
  const node = new StackNode();
  for (let cycle = 0; cycle < 5; cycle++) {
    node.configure({ widgets_values: structuredClone(rows) });
    assert.deepEqual(node.serialize().widgets_values, rows);
    for (const widget of node.widgets.filter((widget) =>
      widget.name.startsWith("charlierz_lora_"),
    )) {
      assert.equal(widget.serialize, false);
      assert.equal(widget.value, null);
    }
  }
});

test("Clean & Sort drops missing LoRAs, repoints moved ones, and sorts", async () => {
  const row = (lora) => ({ on: true, lora, strength: 0.7, strengthTwo: null });
  const node = new StackNode();
  node.configure({
    widgets_values: [row("z.safetensors"), row("gone.safetensors"), row(null), row("old/b.safetensors")],
  });
  availableLoras = ["a.safetensors", "new/b.safetensors", "z.safetensors"];

  const button = node.widgets.find((widget) => widget.name === "charlierz_lora_resort");
  button.mouse({ type: "pointerdown" }, [0, 0], node);
  await new Promise((resolve) => setTimeout(resolve));

  assert.deepEqual(savedRows(node), [row("new/b.safetensors"), row("z.safetensors")]);
});

test("rows marked adapt keep the flag through save and load; unmarked rows stay unchanged", () => {
  const node = new StackNode();
  node.configure({ widgets_values: structuredClone(rows) });
  const row = node.widgets.find((widget) => widget.name === "lora_2");

  row.mouse({ type: "contextmenu" }, [0, 0], node);
  lastMenuItems.find((item) => item?.content?.includes("Adapt on load")).callback();

  const saved = savedRows(node);
  assert.deepEqual(saved[1], { ...rows[1], adapt: true });
  assert.deepEqual(saved.filter((_, index) => index !== 1), rows.filter((_, index) => index !== 1));

  const reloaded = new StackNode();
  reloaded.configure(node.serialize());
  assert.deepEqual(savedRows(reloaded), saved);

  row.mouse({ type: "contextmenu" }, [0, 0], node);
  const item = lastMenuItems.find((entry) => entry?.content?.includes("Adapt on load"));
  assert.ok(item.content.startsWith("✔"));
  item.callback();
  assert.deepEqual(savedRows(node), rows);
});
