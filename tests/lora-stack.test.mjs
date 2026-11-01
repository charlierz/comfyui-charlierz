import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(
  new URL("../web/js/lora-stack.js", import.meta.url),
  "utf8",
);
let extension;
vm.runInNewContext(
  source.replace('import { app } from "/scripts/app.js";', ""),
  {
    app: {
      registerExtension(value) {
        extension = value;
      },
    },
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
