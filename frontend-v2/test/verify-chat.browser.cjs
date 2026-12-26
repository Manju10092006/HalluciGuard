const assert = require('node:assert/strict');
const { createServer } = require('node:http');
const { once } = require('node:events');
const { spawn } = require('node:child_process');
const path = require('node:path');
const fs = require('node:fs');
const { chromium } = require('playwright-core');

const frontend = path.resolve(__dirname, '..');
const next = path.join(frontend, '.next');
const standalone = path.join(next, 'standalone');


(async () => {
  if (!fs.existsSync(path.join(standalone, 'server.js'))) {
    throw new Error('Build with NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:18765 first.');
  }
  fs.cpSync(path.join(next, 'static'), path.join(standalone, '.next', 'static'), { recursive: true });
  fs.cpSync(path.join(frontend, 'public'), path.join(standalone, 'public'), { recursive: true });
  const requests = [];
  const api = createServer(async (req, res) => {
    res.setHeader('Access-Control-Allow-Origin', 'http://127.0.0.1:18766');
    res.setHeader('Access-Control-Allow-Headers', 'content-type');
    res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
    if (req.method === 'OPTIONS') { res.writeHead(204).end(); return }
    if (req.method !== 'POST' || req.url !== '/verify') { res.writeHead(404).end(); return }
    let body = '';
    for await (const part of req) body += part;
    const received = JSON.parse(body);
    requests.push([received.user_query, received.generation_mode]);
    if (received.user_query === 'Offline failure fixture') { res.writeHead(503).end(); return }
    if (received.user_query === 'Oversized display fixture') {
      res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({
        terminal_status: 'accepted', verification_status: 'verified_and_accepted',
        judge_result: { decision: 'ACCEPT' }, final_response: 'OVERLIMIT ANSWER MARKER',
        verifier: { claim_evidence: Array.from({ length: 65 }, (_, i) => ({ claim_text: `OVERLIMIT CLAIM ${i}`, verdict: 'verified' })) },
      }));
      return;
    }
    const held = received.user_query === 'Review fixture';
    res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({
      terminal_status: held ? 'human_review' : 'accepted',
      verification_status: held ? 'human_review_required' : 'verified_and_accepted',
      judge_result: { decision: held ? 'ABSTAIN' : 'ACCEPT' },
      final_response: held ? 'UNAPPROVED ANSWER MARKER' : 'Fixture: the east gate closes at six.',
      draft_response: 'RAW DRAFT MARKER',
      verifier: { claim_evidence: [{ claim_text: 'The east gate closes at six.', verdict: held ? 'unverified' : 'verified', evidence: [
        { title: 'Reported hours', source: 'Fixture City', snippet: 'East gate hours: 9 a.m. to 6 p.m.', entailment_label: 'neutral', url: 'https://example.test/hours' },
      ] }] },
      agent_outcomes: { verifier: { executed: true, status: 'completed' }, corrector: { executed: false, status: 'not_required' } },
    }));
  });
  api.listen(18765, '127.0.0.1');
  await once(api, 'listening');
  const app = spawn(process.execPath, ['server.js'], {
    cwd: standalone, stdio: 'inherit',
    env: { ...process.env, NEXT_TELEMETRY_DISABLED: '1', HOSTNAME: '127.0.0.1', PORT: '18766' },
  });
  let browser;
  try {
    const origin = 'http://127.0.0.1:18766';
    for (let attempt = 0; attempt < 40; attempt++) {
      try { if ((await fetch(origin + '/chat')).ok) break; } catch {}
      await new Promise(resolve => setTimeout(resolve, 500));
    }
    browser = await chromium.launch({ executablePath: process.env.CHROMIUM_BIN || undefined });
    const context = await browser.newContext({ reducedMotion: 'reduce', viewport: { width: 1280, height: 900 } });
    await context.route('**/*', route => /^(http:\/\/127\.0\.0\.1:(18765|18766))(\/|$)/.test(route.request().url()) ? route.continue() : route.abort());
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(origin+'/chat', {waitUntil: 'domcontentloaded'});
    await page.getByLabel('Verification input').fill('Release fixture');
    await page.getByRole('button', { name: 'Send query' }).click();
    await page.getByText('Fixture: the east gate closes at six.', { exact: true }).waitFor();
    const traceToggle = page.getByText('Verification pipeline details', { exact: true });
    await traceToggle.focus();
    await traceToggle.press('Enter');
    await page.getByText('Not required', { exact: false }).waitFor();
    await page.getByRole('button', { name: /Evidence trace/ }).click();
    await page.getByRole('button', { name: 'Inspect passage: Reported hours' }).click();
    await page.getByRole('dialog').getByText('Neutral passage', { exact: true }).first().waitFor();
    await page.keyboard.press('Escape');
    await page.getByLabel('Verification input').fill('Review fixture');
    await page.getByRole('button', { name: 'Submit claim for verification' }).click();
    await page.getByText('No answer was released.', { exact: true }).waitFor();
    await page.getByText('Human review required', { exact: true }).first().waitFor();
    assert.equal(await page.getByText('RAW DRAFT MARKER', { exact: true }).count(), 0);
    assert.equal(await page.getByText('UNAPPROVED ANSWER MARKER', { exact: true }).count(), 0);
    await page.getByLabel('Verification input').fill('Offline failure fixture');
    await page.getByRole('button', { name: 'Submit claim for verification' }).click();
    await page.getByRole('status').getByText('No verification result was received.', { exact: false }).waitFor();
    await page.getByLabel('Verification input').fill('Oversized display fixture');
    await page.getByRole('button', { name: 'Submit claim for verification' }).click();
    await page.getByRole('status').getByText('No part of that response was shown.', { exact: false }).waitFor();
    assert.equal(await page.getByRole('article', { name: 'Verification result' }).count(), 2);
    assert.equal(await page.getByText('OVERLIMIT ANSWER MARKER', { exact: true }).count(), 0);
    assert.equal(await page.getByText(/OVERLIMIT CLAIM/).count(), 0);
    await page.getByLabel('Verification input').fill('Release fixture');
    await page.getByRole('button', { name: 'Submit claim for verification' }).click();
    await page.getByText('Fixture: the east gate closes at six.', { exact: true }).last().waitFor();
    await page.waitForFunction(() => document.querySelectorAll('article[aria-label="Verification result"]').length === 3);
    assert.deepEqual(requests, ['Release fixture', 'Review fixture', 'Offline failure fixture', 'Oversized display fixture', 'Release fixture'].map(q => [q, 'normal']));
    assert.deepEqual(errors, []);
    console.log('PASS: Desktop Chromium /chat: released answer, neutral evidence drawer, skipped stage, review hides draft, 503 shows no invented result, oversized response withheld and next request succeeds.');
    const mobile = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'reduce' });
    await mobile.route('**/*', route => /^(http:\/\/127\.0\.0\.1:(18765|18766))(\/|$)/.test(route.request().url()) ? route.continue() : route.abort());
    const phone = await mobile.newPage();
    await phone.goto(origin+'/chat', {waitUntil: 'domcontentloaded'});
    await phone.getByLabel('Verification input').fill('Release fixture');
    await phone.getByRole('button', { name: 'Send query' }).click();
    await phone.getByText('Fixture: the east gate closes at six.', { exact: true }).waitFor();
    await phone.getByRole('article', { name: 'Verification result' }).getByText('CASE FILE / VERIFICATION').waitFor();
    assert.equal(await phone.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await phone.getByRole('button', { name: /Evidence trace/ }).click();
    await phone.getByRole('button', { name: 'Inspect passage: Reported hours' }).click();
    const mobileDrawer = await phone.getByRole('dialog').boundingBox();
    assert.ok(mobileDrawer.width <= 390);
    await phone.keyboard.press('Escape');
    await phone.getByLabel('Verification input').fill('Oversized display fixture');
    await phone.getByRole('button', { name: 'Submit claim for verification' }).click();
    await phone.getByRole('status').getByText('No part of that response was shown.', { exact: false }).waitFor();
    assert.equal(await phone.getByRole('article', { name: 'Verification result' }).count(), 1);
    assert.equal(await phone.getByText('OVERLIMIT ANSWER MARKER', { exact: true }).count(), 0);
    console.log('PASS: 390px Chromium /chat: released answer and over-budget response not displayed.');
  } finally {
    if (browser) await browser.close();
    app.kill();
    api.close();
  }
})().catch(err => { console.error(err); process.exitCode = 1 });
