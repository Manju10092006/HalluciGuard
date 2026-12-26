// Exact PR59 build + PR61 real FastAPI routes, no real graph/provider dependencies.
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');
const { createServer } = require('node:http');
const { once } = require('node:events');
const { chromium } = require('playwright-core');

const frontend = path.resolve(__dirname, '..');
const root = path.resolve(process.env.PAIR_BACKEND_ROOT || '.');
const fixturePath = path.join(__dirname, 'pair-api-fixture.py');
const next = path.join(frontend, '.next');
const standalone = path.join(next, 'standalone');
const frontendOrigin = 'http://127.0.0.1:8765';
const apiOrigin = 'http://127.0.0.1:8766';
const deniedOrigin = 'http://127.0.0.1:8767';
const pins = {
  'src/app/chat/page.tsx': '481914f99399a0ee2380c479fd6f59cef2d38909',
  'src/components/shell/HalluciGuardShell.jsx': '2fe3f1d8d80817f5ad749ec7f13c2b7f604bf5d8',
  'src/lib/verify-chat.mjs': 'fa508071ec7c6cf85a9cbbc901c16df460867bea',
  'src/lib/verification-report.mjs': 'f2c27ca09c94f6cdb4463c987f6b98d0bf7fb408',
};
function gitBlob(file) {
  const data = fs.readFileSync(file);
  return crypto.createHash('sha1').update('blob ' + data.length + '\0').update(data).digest('hex');
}
function wait(ms) { return new Promise(resolve => setTimeout(resolve, ms)); }
async function reserve(port, handler) {
  const server=createServer(handler || ((_req,res)=>res.writeHead(503).end()));
  await new Promise((resolve,reject)=>{
    server.once('error',reject);
    server.listen({host:'127.0.0.1',port,exclusive:true},resolve);
  });
  return server;
}
async function closeServer(server) {
  if (!server?.listening) return;
  server.closeAllConnections();
  await new Promise((resolve,reject)=>server.close(err=>err?reject(err):resolve()));
}
function processMarker(child, regex) {
  return new Promise((resolve,reject)=>{
    let log='';
    const timer=setTimeout(()=>reject(new Error('Own process startup marker not observed')),20000);
    child.once('error',error=>{clearTimeout(timer);reject(error);});
    child.once('exit',code=>{clearTimeout(timer);reject(new Error('Process exited before startup marker: '+code));});
    child.stdout.on('data',chunk=>{
      process.stdout.write(chunk);
      log+=chunk.toString();
      if(regex.test(log)){clearTimeout(timer);resolve();}
    });
  });
}
async function ready(url, child) {
  for (let i = 0; i < 60; i++) {
    if (child.exitCode !== null) throw new Error('Fixture process exited before readiness');
    try { if ((await fetch(url)).ok) return; } catch {}
    await wait(250);
  }
  throw new Error('Fixture readiness timeout: ' + url);
}
async function stop(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  const waitExit = once(child, 'exit').catch(() => {});
  child.kill('SIGTERM');
  await Promise.race([waitExit, wait(1500)]);
  if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
}
const cases = ['Pair accepted', 'Pair held', 'Pair missing', 'Pair conflict', 'Pair failure', 'Pair display limit', 'Pair byte limit'];

(async () => {
  assert.ok(process.env.PAIR_BACKEND_ROOT, 'PAIR_BACKEND_ROOT must point to exact PR61 checkout');
  assert.ok(fs.existsSync(path.join(standalone, 'server.js')), 'Fresh standalone build with NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8766 required');
  for (const [file, sha] of Object.entries(pins)) assert.equal(gitBlob(path.join(frontend,file)),sha,'Pinned frontend file mismatch: '+file);
  // Do not reuse a build from an older revision or another backend origin.
  fs.cpSync(path.join(next,'static'),path.join(standalone,'.next','static'),{recursive:true});
  fs.cpSync(path.join(frontend,'public'),path.join(standalone,'public'),{recursive:true});
  const env = { PATH: process.env.PATH || '/usr/bin:/bin', PYTHONDONTWRITEBYTECODE:'1', NEXT_TELEMETRY_DISABLED:'1' };
  let backend, app, browser, untrusted, apiReservation, frontendReservation;
  try {
    // Reserve every loopback port before making any HTTP request. Fail closed
    // on conflict, then require the started child's own bind/ready marker.
    frontendReservation=await reserve(8765);
    apiReservation=await reserve(8766);
    untrusted=await reserve(8767,(_req,res)=>{
      res.writeHead(200,{'Content-Type':'text/html'}).end('<!doctype html><title>Local CORS denial fixture</title>');
    });
    await closeServer(apiReservation);
    backend = spawn(process.env.PAIR_PYTHON || 'python', ['-B', fixturePath, '--backend-root', root],
      {stdio:['ignore','pipe','inherit'], env});
    await processMarker(backend,/PAIR_FIXTURE_BOUND/);
    await ready(apiOrigin + '/health', backend);
    await closeServer(frontendReservation);
    app = spawn(process.execPath, ['server.js'], {cwd:standalone,stdio:['ignore','pipe','inherit'],
      env:{...env, HOSTNAME:'127.0.0.1', PORT:'8765'}});
    await processMarker(app,/Ready in/i);
    await ready(frontendOrigin + '/chat', app);

    // Verify the API's actual middleware (not a manually-added response header).
    for (const [origin,expectedStatus] of [[frontendOrigin,200],[deniedOrigin,400]]) {
      const res=await fetch(apiOrigin+'/verify',{method:'OPTIONS',headers:{
        Origin:origin,'Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'content-type',
      }});
      assert.equal(res.status,expectedStatus);
      assert.equal(res.headers.get('access-control-allow-origin'),expectedStatus===200?frontendOrigin:null);
    }

    browser=await chromium.launch({executablePath:process.env.CHROMIUM_BIN || undefined,
      args:['--no-sandbox','--disable-dev-shm-usage']});
    const context=await browser.newContext({acceptDownloads:true,reducedMotion:'reduce',viewport:{width:1280,height:900}});
    const externalBlocked=[];
    await context.route('**/*',route=>{
      const url=route.request().url();
      if ([frontendOrigin,apiOrigin,deniedOrigin].some(origin=>url===origin || url.startsWith(origin+'/'))
          || url.startsWith('blob:'+frontendOrigin+'/')) return route.continue();
      externalBlocked.push('blocked non-loopback request');
      return route.abort();
    });
    const deniedPage=await context.newPage();
    await deniedPage.goto(deniedOrigin+'/');
    assert.equal(await deniedPage.evaluate(async api=>{
      try {
        await fetch(api+'/verify',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({user_query:'Pair accepted',generation_mode:'normal'}),credentials:'omit'});
        return 'unexpected success';
      } catch { return 'CORS denied'; }
    },apiOrigin),'CORS denied');
    assert.deepEqual((await fetch(apiOrigin+'/__pair_fixture_seen').then(r=>r.json())).seen,[]);
    await deniedPage.close();

    // CORS visibility alone is insufficient; send a direct POST bearing the
    // denied Origin without preflight and prove server-side admission refused it.
    const blockedPost=await fetch(apiOrigin+'/verify',{method:'POST',headers:{
      Origin:deniedOrigin,'Content-Type':'application/json'},
      body:JSON.stringify({user_query:'Pair accepted',generation_mode:'normal'}),
    });
    assert.equal(blockedPost.status,403);
    assert.equal(blockedPost.headers.get('access-control-allow-origin'),null);
    assert.deepEqual((await fetch(apiOrigin+'/__pair_fixture_seen').then(r=>r.json())).seen,[]);

    const page=await context.newPage();
    const errors=[],downloads=[],posts=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.on('download',item=>downloads.push(item));
    page.on('request',request=>{
      if (request.url()===apiOrigin+'/verify' && request.method()==='POST') posts.push(request.postDataJSON());
    });
    await page.goto(frontendOrigin+'/chat',{waitUntil:'domcontentloaded'});
    async function submit(query, first=false) {
      await page.getByLabel('Verification input').fill(query);
      const expected=page.waitForResponse(r=>r.url()===apiOrigin+'/verify'&&r.request().method()==='POST');
      await page.getByRole('button',{name:first?'Send query':'Submit claim for verification'}).click();
      return expected;
    }

    let response=await submit(cases[0],true);
    assert.equal(response.status(),200);
    let wire=await response.json();
    assert.equal(wire.final_response,'Released fixture answer.');
    await page.getByText('Released fixture answer.',{exact:true}).waitFor();
    assert.equal(downloads.length,0);
    const accepted=page.getByRole('article',{name:'Verification result'}).first();
    const button=accepted.getByRole('button',{name:'Download this released verification report (JSON)'});
    const [download]=await Promise.all([page.waitForEvent('download'),button.click()]);
    assert.equal(download.suggestedFilename(),'halluciguard-verification-report.json');
    assert.equal(await download.failure(),null);
    const exported=fs.readFileSync(await download.path(),'utf8');
    const report=JSON.parse(exported);
    assert.equal(report.answer,wire.final_response);
    assert.match(report.release,/not independent verification/);
    assert.equal(report.passages[0].reportedOrigin,'https://example.test');
    assert.equal(report.claims[0].text,'Fixture east gate closes at six.');
    for (const value of ['DRAFT SENTINEL','Pair accepted','example.test/hours','diagnostic_response'])
      assert.equal(exported.includes(value),false,'Report leaked '+value);
    assert.equal(posts.length,1,'Download must not post to verifier');

    for (let i=1;i<=3;i++) {
      response=await submit(cases[i]);
      assert.equal(response.status(),200);
      wire=await response.json();
      assert.equal(wire.final_response,null);
      if (i===1) assert.equal(wire.diagnostic_response,'HELD SENTINEL');
      if (i===2) assert.equal(wire.release_blocked_reason,'missing_final_response');
      if (i===3) assert.equal(wire.release_blocked_reason,'acceptance_markers_inconsistent');
      await page.waitForFunction(expected=>document.querySelectorAll('article[aria-label="Verification result"]').length===expected,i+1);
      const held=page.getByRole('article',{name:'Verification result'}).filter({hasText:'No answer was released.'});
      assert.equal(await held.count(),i);
      assert.equal(await held.getByRole('button',{name:'Download this released verification report (JSON)'}).count(),0);
    }
    response=await submit(cases[4]);
    assert.equal(response.status(),500);
    await page.getByRole('status').getByText('No verification result was received.',{exact:false}).waitFor();
    response=await submit(cases[5]);
    assert.equal(response.status(),200);
    await page.getByRole('status').getByText('No part of that response was shown.',{exact:false}).waitFor();
    assert.equal(await page.getByRole('article',{name:'Verification result'}).count(),4);
    assert.equal(await page.getByRole('button',{name:'Download this released verification report (JSON)'}).count(),1);
    for(const marker of ['DRAFT SENTINEL','HELD SENTINEL','CONFLICT SENTINEL','OVERLIMIT SENTINEL'])
      assert.equal(await page.getByText(marker,{exact:false}).count(),0);
    assert.equal(downloads.length,1);

    // The six-attempt budget is deliberate, so run the byte ceiling in a fresh chat.
    await page.getByTitle('Start new chat / verification').click();
    response=await submit(cases[6],true);
    assert.equal(response.status(),200);
    assert.ok(Number(response.headers()['content-length'])>8*1024*1024);
    await page.getByRole('status').getByText('No verification result was received.',{exact:false}).waitFor();
    assert.equal(await page.getByRole('article',{name:'Verification result'}).count(),0);
    assert.equal(await page.getByText('BYTE LIMIT SENTINEL',{exact:true}).count(),0);
    assert.equal(await page.getByRole('button',{name:'Download this released verification report (JSON)'}).count(),0);
    assert.equal(downloads.length,1);
    assert.deepEqual(posts,cases.map(user_query=>({user_query,generation_mode:'normal'})));
    assert.deepEqual((await fetch(apiOrigin+'/__pair_fixture_seen').then(r=>r.json())).seen,cases);
    assert.deepEqual(errors,[]);
    console.log('PASS actual PR59 standalone Next route + actual PR61 FastAPI loopback /verify, synthetic graph only: 7 cases, real CORS allowed/denied, explicit report, no draft leaks or invented success. Non-loopback requests blocked:',externalBlocked.length);
  } finally {
    if(browser) await browser.close();
    await stop(app);
    await stop(backend);
    await closeServer(untrusted);
    await closeServer(apiReservation);
    await closeServer(frontendReservation);
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
