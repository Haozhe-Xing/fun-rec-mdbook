// Run with Node, Chrome and playwright-core. Uses only the standalone pages in src.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const {pathToFileURL} = require('node:url')
const {chromium} = require('playwright-core')

async function check() {
  const browser = await chromium.launch({channel:'chrome',headless:true})
  const issues = []
  const counts = {}
  try {
    const page = await browser.newPage()
    let file
    page.on('pageerror', error => issues.push([file, error.message]))
    for (const lang of ['zh','en']) {
      const folder = path.resolve(__dirname, '..', 'src', lang, 'viz')
      counts[lang] = {}
      for (const name of fs.readdirSync(folder).filter(n => n.endsWith('.html'))) {
        file = lang + '/' + name
        const url = pathToFileURL(path.join(folder, name))
        await page.setViewportSize({width:1160,height:760})
        await page.goto(url.href)
        const {steps, failures} = await page.evaluate(lang => {
          const errors = new Set()
          const byId = id => document.getElementById(id)
          const next = byId('next') || byId('btnNext')
          if (!next || !document.documentElement.lang.startsWith(lang)) errors.add('controls or language')
          let previous = '', steps = 0
          while (steps < 40) {
            const text = document.body.innerText
            if (text === previous) break
            if (/NaN|undefined/.test(text)) errors.add('invalid output')
            if (lang === 'en' && /[\u4e00-\u9fff]/.test(text)) errors.add('untranslated text')
            if (document.documentElement.scrollWidth > innerWidth+2) errors.add('overflow')
            previous = text
            steps++
            next?.click()
          }
          if (steps < 2 || steps === 40) errors.add('no progress or missing final step')
          if (byId('auto')) {
            byId('reset').click()
            byId('auto').click()
            if (!/Pause|暂停/.test(byId('auto').textContent)) errors.add('missing pause')
            byId('reset').click()
            if (/Pause|暂停/.test(byId('auto').textContent)) errors.add('still playing after reset')
          }
          return {steps,failures:[...errors]}
        }, lang)
        counts[lang][name] = steps
        if (failures.length) issues.push([file,failures])

        if (name === 'part12-allocation.html') {
          await page.click('#btnReset')
          const snapshot = () => page.locator('.stage').innerText()
          const start = await snapshot()
          assert.equal(await page.locator('#ledger tbody tr:last-child td:first-child').innerText(),
            lang === 'zh' ? '合计' : 'Total')
          await page.click('#btnAuto')
          await page.waitForFunction(() => step >= 2, null, {timeout: 6000})
          await page.click('#btnAuto')
          assert.equal(await page.evaluate(() => timer), null)
          await page.click('#btnReset')
          assert.equal(await snapshot(), start)
          for (let i = 0; i < 5; i++) {
            const before = await snapshot()
            await page.click('#btnNext')
            const after = await snapshot()
            if (i === 0) assert.match(after, lang === 'zh'
              ? /可用 300 · 条件比例 0\.8333 · 缺口 0/
              : /Available 300 · Rate 0\.8333 · Shortfall 0/)
            await page.click('#btnPrev')
            assert.equal(await snapshot(), before)
            await page.click('#btnNext')
            assert.equal(await snapshot(), after)
          }
          const report = await page.evaluate(() => {
            const p = plan(3)
            const expected = [0, 0, 0, 0]
            supply.forEach((n,i) => {
              let last = 0
              for (const [a, high] of intervals(i,p)) {
                if (high < last || high > 1) throw Error('invalid HWM interval')
                expected[a] += (high - last) * n
                last = high
              }
              if (last !== 1) throw Error('incomplete HWM intervals')
            })
            for (let i = 0; i < end && step < end; i++) advance()
            if (step !== end) throw Error('HWM replay stalled')
            const rows = Array.from(document.querySelectorAll('#ledger tbody tr'))
            return {expected,actual:rows.map(row => Number(row.cells[3].textContent))}
          })
          assert.deepEqual(report.expected.map(Math.round), [250,300,200,250])
          assert.equal(report.actual[4], 1000)
          assert.equal(report.actual.slice(0,4).reduce((a,b)=>a+b), 1000)
          const final = await snapshot()
          await page.click('#btnPrev')
          await page.click('#btnNext')
          assert.equal(await snapshot(), final)
          await page.fill('#d2','700')
          await page.press('#d2','Tab')
          assert.deepEqual(await page.evaluate(() => [step,plan(3).order]), [0,[0,2,1]])
        }
        if (name === 'part8-beamsearch.html') {
          const paths = await page.evaluate(() => {
            reset()
            const seen = []
            for (let i=0;i<3;i++) {
              next()
              seen.push(Array.from(document.querySelectorAll('.tok.green'),
                item => Number(item.firstChild.textContent.split(' ').at(-1))))
            }
            next()
            return [seen, document.querySelector('#codepre').innerText.trim().split(/\n+/)]
          })
          assert.deepEqual(paths[0], [[341],[567],[89,102]])
          assert.deepEqual(paths[1], ['[341,567,89] → A', '[341,567,102] → B'])
        }
        if (name === 'part5-ips.html') {
          assert.deepEqual(await page.evaluate(() => stages.slice(-2).map(s => [s.r,Number(s.gap)])),
            [[4.3,0.2],[2,2.5]])
        }
        if (name.endsWith('-auction.html')) {
          const check = await page.evaluate(() => {
            const prices = (m,bids) => settle(m,bids).res.map(row => Number(row.pay.toFixed(4)))
            const b = [4,3,2]
            return [prices("GSP",b),prices(methods[2],b),prices("VCG",b),prices("VCG",[4,2.5,2]),
              prices('GSP',[0.4,2,0.1]),settle("VCG",[0,0,0]).order]
          })
          assert.deepEqual(check, [[3,2,.5],[1.5,1,.5],[2.125,1.25,.5],[1.875,1.25,.5],[0,.5,0],[]])
        }
        if (name.endsWith('-attribution.html')) {
          assert.deepEqual(await page.evaluate(() => Array.from({length:5}, () => {
            document.getElementById('next').click()
            return document.querySelectorAll('.jnode.hot').length
          })),[1,1,3,1,2])
        }
        if (name.endsWith('-bid-shading.html')) {
          assert(await page.evaluate(() => [2,4,6,10].every(v => {
            const {bstar,max} = optimum(v)
            if (ES(0,v)!==0 || ES(v,v)!==0 || ES(v+1,v)>=0 || bstar<=0 || bstar>=v) return false
            for(let i=0;i<=120;i++) if (ES(i/10,v)>max+1e-8) return false
            return true
          })))
        }
        await page.setViewportSize({width:375,height:760})
        await page.goto(url.href+'?embed')
        if (await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2)) issues.push([file,'mobile overflow'])
      }
    }
    assert.deepEqual(counts.zh,counts.en)
    assert.deepEqual(issues,[])
    console.log(Object.keys(counts.en).length,'demo pairs,',Object.values(counts.en).reduce((a,b)=>a+b,0)*2,'states verified')
  } finally { await browser.close() }
}
check().catch(error=>{ console.error(error); process.exitCode=1 })
