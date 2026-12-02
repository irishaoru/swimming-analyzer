type AnalysisResponse = Pick<Response, 'ok' | 'status' | 'json'>;
type Request = (url: string, options?: RequestInit) => Promise<AnalysisResponse>;

type Health =
  | { state: 'ready' | 'busy' | 'no_response' | 'unexpected' }
  | { state: 'http_error'; status: number };

const STARTUP_WINDOW_MS = 70_000;
const HEALTH_REQUEST_MS = 8_000;
const ANALYSIS_REQUEST_MS = 240_000;

export async function checkHealth(
  request: Request, origin: string, timeoutMs = HEALTH_REQUEST_MS,
): Promise<Health> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await request(`${origin}/api/health`, {
      signal: controller.signal,
      headers: { Accept: 'application/json' },
    });
    if (!response.ok) return { state: 'http_error', status: response.status };
    const body = await response.json().catch(() => null);
    if (body?.status !== 'ok') return { state: 'unexpected' };
    return { state: body.analysis_busy === true ? 'busy' : 'ready' };
  } catch {
    return { state: 'no_response' };
  } finally {
    clearTimeout(timeout);
  }
}

export async function waitForAnalysisServer(
  request: Request, origin: string, onWaiting: () => void,
): Promise<string | null> {
  const deadline = Date.now() + STARTUP_WINDOW_MS;
  let health: Health;
  while (true) {
    health = await checkHealth(request, origin, Math.min(HEALTH_REQUEST_MS, Math.max(1, deadline - Date.now())));
    if (health.state === 'ready') return null;
    if (health.state === 'busy') return 'Another video is being analyzed. Try again shortly.';
    if (health.state === 'http_error' && health.status < 500) {
      return `The analysis server returned HTTP ${health.status} during its readiness check. Check the backend URL or try again later.`;
    }

    const remaining = deadline - Date.now();
    if (remaining <= 0) break;
    onWaiting();
    await new Promise<void>((resolve) => setTimeout(resolve, Math.min(2500, remaining)));
    if (Date.now() >= deadline) break;
  }

  if (health.state === 'http_error') {
    return `The analysis server didn’t become ready (HTTP ${health.status}). It may still be starting or temporarily unavailable. Try again shortly.`;
  }
  if (health.state === 'unexpected') {
    return 'The backend URL responded, but the analysis API still isn’t ready. Check the URL or try again shortly.';
  }
  return 'The analysis server didn’t respond. Check your connection or try again shortly if the server is starting.';
}

export async function uploadForAnalysis(
  request: Request, origin: string, data: FormData,
): Promise<{ response: AnalysisResponse } | { error: string }> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), ANALYSIS_REQUEST_MS);
  try {
    return { response: await request(`${origin}/api/analyze`, {
      method: 'POST', body: data, signal: controller.signal,
    }) };
  } catch {
    return { error: controller.signal.aborted
      ? 'The upload or analysis took too long. The server may still be processing it. Wait before trying again with a shorter clip.'
      : 'The upload or analysis connection was interrupted. Check your connection and try again.' };
  } finally {
    clearTimeout(timeout);
  }
}

export async function describeAnalysisError(
  request: Request, origin: string, response: AnalysisResponse,
): Promise<string> {
  const body = await response.json().catch(() => null);
  if (typeof body?.detail === 'string') return body.detail;
  const status = response.status;
  if (status === 413) return 'This video is too large to upload. Choose a smaller clip.';
  if (status === 415) return 'This video format isn’t supported. Choose an MP4 or MOV.';
  if ([502, 503, 504].includes(status)) {
    const health = await checkHealth(request, origin);
    if (health.state === 'busy') {
      return `The analysis connection dropped (HTTP ${status}), and the server is still busy. Wait before trying again.`;
    }
    if (health.state === 'ready') {
      return `The analysis was interrupted (HTTP ${status}). The server is responding again. Try again with a shorter clip.`;
    }
    return `The analysis was interrupted (HTTP ${status}), and the server isn’t ready now. It may be restarting. Try again shortly.`;
  }
  if (status >= 500) return `The server failed while processing the video (HTTP ${status}). Try again or check the server logs.`;
  return `The server rejected the upload (HTTP ${status}). Check the exercise and video and try again.`;
}
