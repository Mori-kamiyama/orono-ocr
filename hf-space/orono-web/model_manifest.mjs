export const GOLD5_ROLE = "order_koruri";
export const BASE_ROLES = Object.freeze(["detector", "recognizer_vertical", "recognizer_horizontal", "vocab"]);
export const READING_ORDERS = Object.freeze(["ndl-xycut", "koruri"]);

export function validateOrder(order) {
  if (!READING_ORDERS.includes(order)) throw new Error("reading order must be ndl-xycut or koruri");
}

export function parseManifest(text, order = "ndl-xycut") {
  validateOrder(order);
  const files = JSON.parse(text);
  if (!Array.isArray(files)) throw new Error("manifest.json must be a JSON array");
  const paths = new Set();
  const roles = new Map();
  for (const file of files) {
    if (!file || typeof file.path !== "string" || file.path === "manifest.json" ||
        !file.path.split("/").every((part) => /^[a-zA-Z0-9_][a-zA-Z0-9._-]*$/.test(part)) ||
        typeof file.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(file.sha256) ||
        typeof file.role !== "string" || !file.role.trim() ||
        paths.has(file.path) || roles.has(file.role)) {
      throw new Error("manifest.json contains an invalid path, SHA-256, or duplicate asset");
    }
    paths.add(file.path);
    roles.set(file.role, file);
  }
  const selected = order === "koruri" ? [...BASE_ROLES, GOLD5_ROLE] : BASE_ROLES;
  return selected.map((role) => {
    if (!roles.has(role)) throw new Error(`manifest.json has no ${role} asset`);
    return roles.get(role);
  });
}
