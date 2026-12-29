export function verificationErrorMessage(error) {
  if (error?.code === "ECONNABORTED" || /timeout/i.test(error?.message || "")) {
    return "Verification timed out before a result was returned. No verdict was produced; your claim is kept below so you can retry.";
  }
  const detail = error?.response?.data?.detail;
  if (typeof detail === "string" && detail.trim()) return detail;
  if (!error?.response) {
    return "The verification service is unavailable. No verdict was produced; your claim is kept below so you can retry.";
  }
  return "The verification service didn't respond. No verdict was produced; your claim is kept below so you can retry.";
}
