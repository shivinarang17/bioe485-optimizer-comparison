import path from "node:path";
import { pathToFileURL } from "node:url";
const { importRuntimeModule } = await import(pathToFileURL(
  "/Users/shivinarang17/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations/container_tools/runtime_helpers.mjs",
).href);
const { FileBlob, PresentationFile } = await importRuntimeModule("@oai/artifact-tool");

const source = "/Users/shivinarang17/Downloads/BIOE485_Final_Presentation (1).pptx";
const presentation = await PresentationFile.importPptx(await FileBlob.load(source));
const snapshot = await presentation.inspect({
  kind: "slide,textbox,shape,image,table,chart,notes,layout",
  maxChars: 30000,
});
console.log(snapshot.ndjson);
