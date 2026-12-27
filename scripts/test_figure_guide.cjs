// Run after the bilingual build with Node, playwright-core and Chrome.
// The checks open local chapters. No server or external resources are needed.
const assert = require('node:assert/strict')
const path = require('node:path')
const {pathToFileURL} = require('node:url')
const {chromium} = require('playwright-core')

async function check() {
  const browser = await chromium.launch({channel: 'chrome'})
  try {
    const page = await browser.newPage({offline: true, reducedMotion: 'reduce'})
    page.setDefaultTimeout(5000)
    const errors = []
    page.on('pageerror', e => errors.push(e.message))
    for (const lang of ['zh', 'en']) {
      const zh = lang === 'zh'
      const root = path.join(__dirname, '../book', lang)
      const open = chapter => page.goto(pathToFileURL(path.join(root, chapter + '.html')).href)
      const figure = key => page.locator('figure.reading-figure').filter({
        has: page.locator('img[src$="/' + key + '.svg"]')
      })
      for (const width of [320, 1280]) {
        await page.setViewportSize({width, height: 800})
        await open('index')
        const home = figure('book-shelf-selection')
        await home.locator('summary').click()
        const original = home.locator('img').first()
        assert.ok(await original.isVisible())
        assert.ok(await original.evaluate(img => img.naturalWidth > 0))
        await home.locator('summary').click()
        assert.ok(await original.isHidden())
        assert.match(await home.innerText(), /182/)
        await home.locator('.fg-options button').last().click()
        assert.match(await home.innerText(), /A \+ C = 176/)

        await open('part2-retrieval/vector-recall-i2i')
        const pairs = figure('item-context-pairs')
        for (const [i, total] of [8, 14, 20].entries()) {
          await pairs.locator('.fg-options button').nth(i).click()
          assert.ok((await pairs.locator('.fg-total').innerText()).includes('= ' + total))
        }
        await pairs.locator('.fg-options button').first().click()
        await pairs.locator('.fg-items button').first().click()
        assert.deepEqual(await pairs.locator('.neighbor').allTextContents(), ['B'])
        const swap = figure('part2-i2i-word2vec')
        await swap.locator('.fg-options button').last().click()
        assert.match(await swap.innerText(), /E · D/)
        const weights = figure('part2-i2i-eges')
        await weights.locator('.fg-options button').last().click()
        assert.deepEqual(await weights.locator('.fg-weight strong').allTextContents(), ['—', '1 / 2', '1 / 2'])
        const booking = figure('part2-i2i-airbnb')
        assert.equal(await booking.locator('.fg-stays span').count(), 6)
        await booking.locator('.fg-options button').last().click()
        assert.equal(await booking.locator('.fg-stays span').count(), 0)

        await open('part4-rerank/greedy-rerank')
        const area = figure('part4-dpp-determinant')
        for (const r of [-1, 0, 0.1, 0.9, 1]) {
          await area.getByRole('slider').fill(String(r))
          assert.ok((await area.locator('.fg-area strong').innerText()).endsWith((1 - r*r).toFixed(2)))
        }
        await open('part6-gr-basic/gr-architecture')
        const mask = figure('part6-2-causal-mask')
        for (let i = 0; i < 4; ++i) {
          await mask.locator('button').nth(i).press('Enter')
          assert.deepEqual(await mask.locator('.active').allTextContents(),
            [0,1,2,3].map(j => j <= i ? '0' : '−∞'))
        }
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
        console.log(lang, width, 'figure checks passed')
      }
    }
    assert.deepEqual(errors, [])
  } finally {
    await browser.close()
  }
}

check().catch(error => { console.error(error); process.exitCode = 1 })
