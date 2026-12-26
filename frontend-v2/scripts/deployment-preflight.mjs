// Static checks only: no backend, tunnel or provider is contacted.
function httpsOrigin(value) {
  if (!value || /[?#]/.test(value)) return null;
  try {
    const url = new URL(value);
    if (url.protocol !== "https:" || url.username || url.password || url.pathname !== "/") return null;
    if (["localhost", "127.0.0.1", "[::1]", "0.0.0.0"].includes(url.hostname) || url.hostname.endsWith(".localhost")) return null;
    return url.origin;
  } catch {
    return null;
  }
}
const frontend = httpsOrigin(process.env.FRONTEND_ORIGIN);
const backend = httpsOrigin(process.env.NEXT_PUBLIC_BACKEND_URL);
const corsOrigins = (process.env.CORS_ORIGINS || "").split(",").map((origin) => origin.trim());
const failures = [];
if (!frontend) failures.push("FRONTEND_ORIGIN must be a deployed HTTPS origin.");
if (!backend) failures.push("NEXT_PUBLIC_BACKEND_URL must be the public HTTPS verifier origin, without credentials or a path.");
if (frontend && backend && frontend === backend) failures.push("The checked deployment layout requires separate origins; no same-origin verifier proxy is validated.");
if (frontend && !corsOrigins.includes(frontend)) failures.push("CORS_ORIGINS must explicitly name the exact frontend origin without a trailing slash.");
if (process.env.N8N_RETRIEVAL_ENABLED?.trim().toLowerCase() !== "false") failures.push("Explicitly set N8N_RETRIEVAL_ENABLED=false in the isolated preview configuration.");
if (failures.length) {
  for (const message of failures) console.error("FAIL:", message);
  process.exitCode = 1;
} else {
  console.log("PASS: separate HTTPS origins, exact CORS entry, and n8n disabled in the supplied configuration.");
  console.log("Not verified: hosted settings, service health, credentials, costs, provider access or deployment readiness.");
}
