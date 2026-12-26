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

async function checkReportDownload(page, downloads) {
  const result = page.getByRole('article', { name: 'Verification result' }).first();
  const button = result.getByRole('button', { name: 'Download this released verification report (JSON)' });
  const before = downloads.length;
  const [download] = await Promise.all([page.waitForEvent('download'), button.click()]);
  assert.equal(download.suggestedFilename(), 'halluciguard-verification-report.json');
  assert.equal(await download.failure(), null);
  const payload = fs.readFileSync(await download.path(), 'utf8');
  const report = JSON.parse(payload);
  assert.equal(report.schema, 'halluciguard-verification-report/v1');
  assert.equal(report.answer, 'Fixture: the east gate closes at six.');
  assert.match(report.release, /not independent verification/);
  assert.equal(report.claims[0].text, 'The east gate closes at six.');
  assert.deepEqual(report.passages.map(p => [p.citationStatus, p.reportedOrigin, p.reportedRelationship]), [
    ['reported_http_url', 'https://example.test', 'Neutral passage'],
    ['unsupported', null, 'Supports claim'],
    ['not_reported', null, 'Neutral passage'],
  ]);
  assert.equal(report.stages.find(s => s.id === 'corrector').reportedOutcome, 'Not required');
  for (const hidden of ['RAW DRAFT MARKER', 'UNAPPROVED ANSWER MARKER', 'OVERLIMIT ANSWER MARKER', 'Release fixture', 'https://example.test/hours', 'https:example.test']) {
    assert.equal(payload.includes(hidden), false, 'report leaked ' + hidden);
  }
  assert.equal(downloads.length, before + 1);
  await result.getByRole('status').getByText('Report download requested.', { exact: false }).waitFor();
}

async function checkDrawerKeyboard(page) {
  const dialog = page.getByRole('dialog');
  await page.waitForFunction(() => document.activeElement?.closest('[role="dialog"]'), null, { timeout: 3000 });
  for (const direction of ['Tab', 'Shift+Tab']) {
    for (let i = 0; i < 4; i++) {
      await page.keyboard.press(direction);
      assert.equal(await dialog.evaluate(node => node.contains(document.activeElement)), true, direction + ' must stay in evidence drawer');
      assert.equal(await dialog.evaluate(() => {
        const style = getComputedStyle(document.activeElement);
        return style.outlineStyle !== 'none' && parseFloat(style.outlineWidth) >= 2;
      }), true, 'keyboard focus must be visibly indicated');
    }
  }
}

async function expectDrawerFocusReturned(page, name) {
  await page.getByRole('dialog').waitFor({ state: 'hidden' });
  await page.waitForFunction(label => document.activeElement?.getAttribute('aria-label') === label, name, { timeout: 3000 });
}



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
    if (received.user_query === 'Delayed fixture') await new Promise(resolve => setTimeout(resolve, 1200));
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
        { title: 'Unsupported URL fixture', source: '<img src=x onerror=window.__citationInjected=1>', snippet: 'A reported excerpt without a navigable citation.', entailment_label: 'entailment', url: 'https:example.test' },
        { title: 'Missing URL fixture', source: 'Named archive only', snippet: 'The verifier supplied this text but no URL.', entailment_label: 'neutral' },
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
    const context = await browser.newContext({ acceptDownloads: true, reducedMotion: 'reduce', viewport: { width: 1280, height: 900 } });
    await context.route('**/*', route => /^(http:\/\/127\.0\.0\.1:(18765|18766))(\/|$)/.test(route.request().url()) || route.request().url().startsWith('blob:http://127.0.0.1:18766/') ? route.continue() : route.abort());
    const page = await context.newPage();
    const errors = [];
    const downloads = [];
    page.on('download', item => downloads.push(item));
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(origin+'/chat', {waitUntil: 'domcontentloaded'});
    await page.getByLabel('Verification input').fill('Release fixture');
    await page.getByRole('button', { name: 'Send query' }).click();
    await page.getByText('Fixture: the east gate closes at six.', { exact: true }).waitFor();
    assert.equal(downloads.length, 0, 'no automatic download');
    await checkReportDownload(page, downloads);
    assert.equal(requests.length, 1, 'download must not contact verifier');
    const traceToggle = page.getByText('Verification pipeline details', { exact: true });
    await traceToggle.focus();
    await traceToggle.press('Enter');
    await page.getByText('Not required', { exact: false }).waitFor();
    await page.getByRole('button', { name: /Evidence trace/ }).click();
    const linkedOpener = page.getByRole('button', { name: 'Inspect passage: Reported hours' });
    await linkedOpener.focus();
    await linkedOpener.press('Enter');
    const linkedDrawer = page.getByRole('dialog');
    await linkedDrawer.getByText('Neutral passage', { exact: true }).first().waitFor();
    const link = linkedDrawer.getByRole('link', { name: 'Open reported URL on example.test (opens in new tab)' });
    assert.equal(await link.getAttribute('href'), 'https://example.test/hours');
    assert.equal(await link.getAttribute('target'), '_blank');
    assert.equal(await link.getAttribute('rel'), 'noopener noreferrer');
    await linkedDrawer.getByText('Fixture City', { exact: true }).waitFor();
    await linkedDrawer.getByText('https://example.test/hours', { exact: true }).waitFor();
    await linkedDrawer.getByText('An available link is not a guarantee of authenticity or destination safety.', { exact: false }).waitFor();
    // Keyboard trap, Escape and return to the actual initiating button.
    await checkDrawerKeyboard(page);
    await page.keyboard.press('Escape');
    await expectDrawerFocusReturned(page, 'Inspect passage: Reported hours');
    await page.getByRole('button', { name: 'Inspect passage: Unsupported URL fixture' }).click();
    const rejectedDrawer = page.getByRole('dialog');
    await rejectedDrawer.getByText('Unsupported or malformed URL; navigation disabled.', { exact: true }).waitFor();
    await rejectedDrawer.getByText('<img src=x onerror=window.__citationInjected=1>', { exact: true }).waitFor();
    assert.equal(await rejectedDrawer.getByRole('link').count(), 0);
    assert.equal(await rejectedDrawer.locator('img,script,[onerror]').count(), 0);
    assert.equal(await page.evaluate(() => window.__citationInjected), undefined);
    await checkDrawerKeyboard(page);
    await rejectedDrawer.getByRole('button', { name: 'Close evidence passage', exact: true }).click();
    await expectDrawerFocusReturned(page, 'Inspect passage: Unsupported URL fixture');
    await page.getByRole('button', { name: 'Inspect passage: Missing URL fixture' }).click();
    const missingDrawer = page.getByRole('dialog');
    await missingDrawer.getByText('No URL was reported.', { exact: true }).waitFor();
    await missingDrawer.getByText('Named archive only', { exact: true }).waitFor();
    assert.equal(await missingDrawer.getByRole('link').count(), 0);
    // Desktop has a visible backdrop to the left of the right-side drawer.
    const bounds = await missingDrawer.boundingBox();
    assert.ok(bounds.x > 100);
    await page.mouse.click(Math.floor(bounds.x / 2), 450);
    await expectDrawerFocusReturned(page, 'Inspect passage: Missing URL fixture');
    await page.getByLabel('Verification input').fill('Review fixture');
    await page.getByRole('button', { name: 'Submit claim for verification' }).click();
    await page.getByText('No answer was released.', { exact: true }).waitFor();
    await page.getByText('Human review required', { exact: true }).first().waitFor();
    const heldCase = page.getByRole('article', { name: 'Verification result' }).filter({ hasText: 'No answer was released.' });
    assert.equal(await heldCase.getByRole('button', { name: 'Download this released verification report (JSON)' }).count(), 0);
    assert.equal(downloads.length, 1);
    assert.equal(await page.getByText('RAW DRAFT MARKER', { exact: true }).count(), 0);
    assert.equal(await page.getByText('UNAPPROVED ANSWER MARKER', { exact: true }).count(), 0);
    await page.getByLabel('Verification input').fill('Offline failure fixture');
    await page.getByRole('button', { name: 'Submit claim for verification' }).click();
    await page.getByRole('status').getByText('No verification result was received.', { exact: false }).waitFor();
    await page.getByLabel('Verification input').fill('Oversized display fixture');
    await page.getByRole('button', { name: 'Submit claim for verification' }).click();
    await page.getByRole('status').getByText('No part of that response was shown.', { exact: false }).waitFor();
    assert.equal(await page.getByRole('article', { name: 'Verification result' }).count(), 2);
    assert.equal(await page.getByRole('button', { name: 'Download this released verification report (JSON)' }).count(), 1);
    assert.equal(downloads.length, 1);
    assert.equal(await page.getByText('OVERLIMIT ANSWER MARKER', { exact: true }).count(), 0);
    assert.equal(await page.getByText(/OVERLIMIT CLAIM/).count(), 0);
    await page.getByLabel('Verification input').fill('Release fixture');
    await page.getByRole('button', { name: 'Submit claim for verification' }).click();
    await page.getByText('Fixture: the east gate closes at six.', { exact: true }).last().waitFor();
    await page.waitForFunction(() => document.querySelectorAll('article[aria-label="Verification result"]').length === 3);
    assert.deepEqual(requests, ['Release fixture', 'Review fixture', 'Offline failure fixture', 'Oversized display fixture', 'Release fixture'].map(q => [q, 'normal']));
    assert.deepEqual(errors, []);
    console.log('PASS: Desktop Chromium /chat: released answer, explicit JSON report, citation disclosure, modal keyboard trap/focus return and disabled malformed/missing links, skipped stage, review hides draft, 503 shows no invented result, oversized response withheld and next request succeeds.');
    // Five previous calls include failed and over-budget responses. One more
    // reaches the chat limit; a delayed response locks navigation/admission.
    await page.getByLabel('Verification input').fill('Delayed fixture');
    await page.getByRole('button', { name: 'Submit claim for verification' }).click();
    await page.getByRole('button', { name: 'Remove this chat' }).waitFor();
    assert.equal(await page.getByRole('button', { name: 'Remove this chat' }).isDisabled(), true);
    assert.equal(await page.getByLabel('Verification input').isDisabled(), true);
    await page.getByTitle('Start new chat / verification').click();
    await page.waitForFunction(() => document.querySelectorAll('article[aria-label="Verification result"]').length === 4);
    await page.getByLabel('Verification input').fill('Blocked seventh fixture');
    await page.getByRole('button', { name: 'Submit claim for verification' }).click();
    await page.getByRole('status').getByText('No query was sent.', { exact: false }).waitFor();
    assert.equal(await page.getByLabel('Verification input').inputValue(), 'Blocked seventh fixture');
    assert.equal(requests.length, 6);
    assert.equal(await page.getByRole('article', { name: 'Verification result' }).count(), 4);

    // Explicit navigation retains the completed and failed cases of the old chat.
    await page.getByTitle('Start new chat / verification').click();
    await page.getByLabel('Verification input').fill('Second conversation fixture');
    await page.getByRole('button', { name: 'Send query' }).click();
    await page.getByText('Fixture: the east gate closes at six.', { exact: true }).waitFor();
    await page.getByRole('complementary', { name: 'Application sidebar' }).getByRole('button', { name: 'Expand sidebar', exact: true }).click();
    await page.locator('.recent-session-item').filter({ hasText: /^Release fixture$/ }).click();
    assert.equal(await page.getByRole('article', { name: 'Verification result' }).count(), 4);
    assert.equal(await page.getByText('Offline failure fixture', { exact: true }).count(), 1);
    assert.equal(await page.getByText('6/6 attempts in this chat', { exact: false }).count(), 1);
    page.once('dialog', dialog => dialog.dismiss());
    await page.getByRole('button', { name: 'Remove this chat' }).click();
    assert.equal(await page.getByRole('article', { name: 'Verification result' }).count(), 4);
    page.once('dialog', dialog => dialog.accept());
    await page.getByRole('button', { name: 'Remove this chat' }).click();
    await page.getByRole('status').getByText('Chat removed from this page’s history.', { exact: false }).waitFor();
    assert.equal(await page.locator('.recent-session-item').filter({ hasText: /^Release fixture$/ }).count(), 0);
    await page.locator('.recent-session-item').filter({ hasText: /^Second conversation fixture$/ }).click();
    assert.equal(await page.getByRole('article', { name: 'Verification result' }).count(), 1);
    assert.equal(requests.length, 7);
    assert.deepEqual(errors, []);
    console.log('PASS: Guest history limit, draft retention, in-flight guard, explicit removal and unrelated chat preservation.');
    const mobile = await browser.newContext({ acceptDownloads: true, viewport: { width: 390, height: 844 }, reducedMotion: 'reduce' });
    await mobile.route('**/*', route => /^(http:\/\/127\.0\.0\.1:(18765|18766))(\/|$)/.test(route.request().url()) || route.request().url().startsWith('blob:http://127.0.0.1:18766/') ? route.continue() : route.abort());
    const phone = await mobile.newPage();
    const mobileDownloads = [];
    phone.on('download', item => mobileDownloads.push(item));
    await phone.goto(origin+'/chat', {waitUntil: 'domcontentloaded'});
    await phone.getByLabel('Verification input').fill('Release fixture');
    await phone.getByRole('button', { name: 'Send query' }).click();
    await phone.getByText('Fixture: the east gate closes at six.', { exact: true }).waitFor();
    assert.equal(mobileDownloads.length, 0, 'no automatic mobile download');
    await checkReportDownload(phone, mobileDownloads);
    await phone.getByRole('article', { name: 'Verification result' }).getByText('CASE FILE / VERIFICATION').waitFor();
    assert.equal(await phone.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await phone.getByRole('button', { name: /Evidence trace/ }).click();
    await phone.getByRole('button', { name: 'Inspect passage: Reported hours' }).click();
    const mobileDrawer = await phone.getByRole('dialog').boundingBox();
    assert.ok(mobileDrawer.width <= 390);
    assert.equal(await phone.getByRole('dialog').getByRole('link', { name: 'Open reported URL on example.test (opens in new tab)' }).getAttribute('href'), 'https://example.test/hours');
    await checkDrawerKeyboard(phone);
    await phone.getByRole('dialog').getByRole('button', { name: 'Close', exact: true }).click();
    await expectDrawerFocusReturned(phone, 'Inspect passage: Reported hours');
    await phone.getByRole('button', { name: 'Inspect passage: Unsupported URL fixture' }).click();
    await phone.getByRole('dialog').getByText('Unsupported or malformed URL; navigation disabled.', { exact: true }).waitFor();
    assert.equal(await phone.getByRole('dialog').getByRole('link').count(), 0);
    await phone.keyboard.press('Escape');
    await expectDrawerFocusReturned(phone, 'Inspect passage: Unsupported URL fixture');
    await phone.getByLabel('Verification input').fill('Oversized display fixture');
    await phone.getByRole('button', { name: 'Submit claim for verification' }).click();
    await phone.getByRole('status').getByText('No part of that response was shown.', { exact: false }).waitFor();
    assert.equal(await phone.getByRole('article', { name: 'Verification result' }).count(), 1);
    assert.equal(await phone.getByText('OVERLIMIT ANSWER MARKER', { exact: true }).count(), 0);
    assert.equal(await phone.getByRole('button', { name: 'Download this released verification report (JSON)' }).count(), 1);
    assert.equal(mobileDownloads.length, 1);
    console.log('PASS: 390px Chromium /chat: released answer, explicit local report, accessible evidence modal and over-budget response not displayed.');
  } finally {
    if (browser) await browser.close();
    app.kill();
    api.close();
  }
})().catch(err => { console.error(err); process.exitCode = 1 });
