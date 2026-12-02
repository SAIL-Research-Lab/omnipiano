import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";

import Ajv2020 from "ajv/dist/2020.js";
import standaloneCode from "ajv/dist/standalone/index.js";


const schemaUrl = new URL(
  "../../omnipiano/experiments/contract/experiment-v3.schema.json",
  import.meta.url,
);
const outputUrl = new URL(
  "../src/generated/experiment-v3-validator.js",
  import.meta.url,
);

const schema = JSON.parse(await readFile(schemaUrl, "utf8"));
const ajv = new Ajv2020({
  allErrors: true,
  strict: false,
  code: { esm: true, source: true },
});
const validate = ajv.compile(schema);
const generated = standaloneCode(ajv, validate).replace(
  /const (func\d+) = require\("ajv\/dist\/runtime\/ucs2length"\)\.default;/,
  "function $1(value) { return Array.from(value).length; }",
);
if (generated.includes("require(")) {
  throw new Error("generated browser validator contains an unsupported CommonJS runtime import");
}
const source = [
  "// Generated from experiment-v3.schema.json. Do not edit by hand.",
  "// Regenerate with: npm run generate:validator",
  generated,
  "",
].join("\n");

const outputPath = fileURLToPath(outputUrl);
await mkdir(dirname(outputPath), { recursive: true });
await writeFile(outputPath, source, "utf8");
