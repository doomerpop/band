const assert = require('node:assert/strict')
const {spawn} = require('node:child_process')
const {once} = require('node:events')
const {join} = require('node:path')
const {chromium} = require('playwright')

async function check(page, url) {
  const errors = []
  page.on('pageerror', error => errors.push(String(error)))
  page.on('response', response => {
    if (!response.ok()) errors.push(response.status() + ' ' + response.url())
  })

  // Observe the real output signal before the muted browser destination.
  await page.addInitScript(() => {
    window.level = window.peak = 0
    const read = AnalyserNode.prototype.getFloatTimeDomainData
    AnalyserNode.prototype.getFloatTimeDomainData = function(data) {
      read.call(this, data)
      window.level = Math.max(...data)
      window.peak = Math.max(window.peak, window.level)
    }
  })
  const reset = () => page.evaluate(() => window.peak = 0)
  const sound = () => page.waitForFunction(() => window.peak > .001)
  const idle = () => page.waitForFunction(() =>
    window.level === 0 && !document.querySelector('.active'))
  await page.goto(url)
  await page.waitForSelector('.key')
  const items = page.locator('.item')
  assert.equal(await items.count(), 8)
  for (let i=0; i<8; i++) {
    await items.nth(i).click()
    await idle()
    await reset()
    await page.keyboard.down('z')
    await sound()
    await page.keyboard.up('z')
    await page.keyboard.press('Escape')
    await idle()
    const keys = new Set()
    for (const id of ['lower', 'higher']) {
      const button = page.locator('#' + id)
      for (let j=0; j<11; j++) {
        const ns = await page.locator('[data-n]').evaluateAll(all => all.map(e => +e.dataset.n))
        for (const n of ns) keys.add(n)
        if (await button.isHidden() || await button.isDisabled()) break
        await button.click()
      }
    }
    assert.equal(keys.size, [88,45,47,46,46,36,40,15][i])
    console.log(await page.locator('h1').innerText(), keys.size, 'reachable')
  }

  await items.first().click()
  await page.keyboard.down('Space')
  await page.keyboard.press('z')
  assert.equal(await page.locator('#sustain').getAttribute('aria-pressed'), 'true')
  assert.equal(await page.locator('.active').count(), 1)
  await page.keyboard.up('Space')
  await idle()
  await reset()
  await page.locator('[data-n="60"]').click({position:{x:20,y:160}})
  await sound()
  await idle()
  await reset()
  await page.keyboard.down('q')
  await page.keyboard.down('e')
  await sound()
  assert.equal(await page.locator('.active').count(), 2)
  await page.keyboard.up('q')
  await page.keyboard.up('e')
  await idle()

  for (const width of [320,390,680,681,768,942,1081,1280]) {
    await page.setViewportSize({width, height:840})
    for (const i of [0,1,4,7]) {
      if (await page.isVisible('#picker')) await page.selectOption('#picker', {index:i})
      else await items.nth(i).click()
      const overflow = await page.evaluate(() =>
        document.body.scrollWidth > document.body.clientWidth + 2 ||
        document.documentElement.scrollWidth > innerWidth ||
        [...document.querySelectorAll('.controls,.pad,.item')].some(e => e.scrollWidth > e.clientWidth + 3))
      assert.ok(!overflow, 'Overflow at ' + width)
    }
  }
  assert.deepEqual(errors, [])
  console.log('Playback, controls and layouts passed')
}

async function main() {
  const server = spawn('python3', [join(__dirname, '../serve.py'), '--port', '0'],
    {stdio:['ignore','pipe','ignore']})
  let browser
  try {
    const [data] = await Promise.race([
      once(server.stdout, 'data'),
      once(server, 'exit').then(() => { throw Error('Preview server exited') })
    ])
    browser = await chromium.launch({channel:'chrome', headless:true, args:['--mute-audio']})
    await check(await browser.newPage(), data.toString().trim())
  } finally {
    server.kill()
    await browser?.close()
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
