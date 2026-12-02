// ComfyUI Frontend Extension: Adds a 1-click "Upload .GGUF File" button directly onto
// JINXAI ZeroNet GGUF nodes using ComfyUI's built-in remote file uploader (/upload/image -> input/gguf).
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_NODES = new Set([
  "JINXAI_ZeroNet_GGUF_Currency",
  "JINXAI_ZeroNet_GGUF_Seed",
  "JINXAI_ZeroNet_VoucherMinter",
  "JINXAI_ZeroNet_EarnReward",
]);

app.registerExtension({
  name: "JINXAI.ZeroNet.GGUFUploadWidget",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!TARGET_NODES.has(nodeData.name)) return;
    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated ? origCreated.apply(this, arguments) : undefined;
      const fileWidget = this.widgets?.find((w) => w.name === "gguf_file" || w.name === "bind_gguf_file");
      if (!fileWidget) return r;

      this.addWidget("button", "Upload .GGUF File", null, () => {
        const inp = document.createElement("input");
        inp.type = "file";
        inp.accept = ".gguf";
        inp.onchange = async () => {
          const file = inp.files?.[0];
          if (!file) return;
          const body = new FormData();
          body.append("image", file, file.name);
          body.append("type", "input");
          body.append("subfolder", "gguf");
          body.append("overwrite", "true");
          try {
            const resp = await api.fetchApi("/upload/image", { method: "POST", body });
            if (!resp.ok) throw new Error(`Upload failed (${resp.status})`);
            const data = await resp.json();
            const uploadedName = data.name || file.name;
            if (Array.isArray(fileWidget.options?.values) && !fileWidget.options.values.includes(uploadedName)) {
              fileWidget.options.values.push(uploadedName);
            }
            fileWidget.value = uploadedName;
            app.graph.setDirtyCanvas(true, true);
          } catch (err) {
            alert("GGUF upload error: " + err.message);
          }
        };
        inp.click();
      });
      return r;
    };
  },
});
