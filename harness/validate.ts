import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { ErrorObject, ValidateFunction } from "ajv";
import Ajv2020 from "ajv/dist/2020.js";
import addFormats from "ajv-formats";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SCHEMA_PATH = path.resolve(HERE, "../schema/session.schema.json");

let validatorPromise: Promise<ValidateFunction> | null = null;

async function getValidator(): Promise<ValidateFunction> {
  if (!validatorPromise) {
    validatorPromise = (async () => {
      const schema = JSON.parse(await readFile(SCHEMA_PATH, "utf8"));
      const ajv = new Ajv2020({ allErrors: true, strict: false });
      addFormats(ajv);
      return ajv.compile(schema);
    })();
  }
  return validatorPromise;
}

export interface ValidationResult {
  valid: boolean;
  errors: string[];
}

function formatError(err: ErrorObject): string {
  const at = err.instancePath || "/";
  return `${at} ${err.message ?? "invalid"}`.trim();
}

export async function validateSession(data: unknown): Promise<ValidationResult> {
  const validate = await getValidator();
  const valid = validate(data) === true;
  const errors = valid ? [] : (validate.errors ?? []).map(formatError);
  return { valid, errors };
}
