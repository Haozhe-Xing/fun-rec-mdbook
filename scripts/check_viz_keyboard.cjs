// Run with Node, Chrome and playwright-core. Browser requests are served directly from src.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const {chromium} = require('playwright-core')

async function checkPage(page, cdp, url, html, embed) {
  await page.route(url, route => route.fulfill({contentType:'text/html; charset=utf-8',body:html}))
  await page.goto(url)
  await page.unroute(url)
  const allocation = url.includes('allocation')
  const id = name => '#' + (allocation ? 'btn' + name[0].toUpperCase() + name.slice(1) : name + (embed?'2':''))
  const status = () => page.locator('#state,#narrative').innerText()
  const playing = () => page.evaluate(() => timer !== null)
  const index = () => page.evaluate(() => typeof cur !== 'undefined' ? cur : step)
  const controls = await page.evaluate(() => [...document.querySelectorAll('input,button')].filter(x=>x.offsetWidth && !x.disabled).map(x=>x.id))
  assert(controls.includes(id('next').slice(1)))
  // Follow the tab order before using shortcuts, so a missing focus target is observable.
  const visited = []
  for (const _ of controls) {
    await page.keyboard.press('Tab')
    visited.push(await page.evaluate(() => document.activeElement.id))
  }
  assert.deepEqual(visited, controls, 'unreachable controls')
  const {nodes} = await cdp.send('Accessibility.getFullAXTree')
  assert(nodes.some(n => !n.ignored && n.properties?.some(p=>p.name==='live' && p.value.value==='polite')), 'missing live region')
  const fields = nodes.filter(n=>['slider','spinbutton'].includes(n.role.value))
  assert(fields.every(n=>n.name?.value), 'unnamed field')
  assert.equal(new Set(fields.map(n=>n.name.value)).size,fields.length,'ambiguous fields')
  assert.equal(fields.length, allocation?3:url.includes('auction')?6:url.includes('bid-shading')?2:/dpp|scaling-law/.test(url)?1:0)
  const use = async (key, name) => {
    await page.locator(id(name)).focus()
    await page.keyboard.press(key)
  }
  if (/bid-shading|scaling-law|allocation/.test(url)){
    assert(nodes.some(n=>n.role.value==='image' && n.name?.value),'unnamed diagram')
  }
  const before = await status()
  await use('Enter','next')
  assert.equal(await index(),1)
  assert.notEqual(before,await status(),'step did not update description')
  await use('Space','prev')
  assert.equal(await index(),0)
  await use('Space','auto')
  assert(await playing())
  await page.keyboard.press('Space')
  assert(!(await playing()))
  await use('Space','auto')
  await use('Enter','next')
  assert(!(await playing()))
  assert.equal(await index(),1)
  if(!allocation){
    await page.keyboard.press('ArrowLeft')
    assert.equal(await index(),0)
    await page.keyboard.press('ArrowRight')
    assert.equal(await index(),1)
  }
  for (const field of await page.locator('input:visible').all()){
    const name = await field.getAttribute('id')
    if(name.startsWith('slb')) await page.evaluate(()=>applyStep(4))
    const initial = await index()
    const value = Number(await field.inputValue())
    await field.focus()
    await page.keyboard.press('ArrowRight')
    if(await field.getAttribute('type')==='range'){
      assert(Number(await field.inputValue())>value,name+' did not increment')
    }
    if(name.startsWith('slb')) assert.equal(await index(),5)
    else if(name==='cslider') assert.equal(await index(),await page.evaluate(()=>scenes.length))
    else assert.equal(await index(),initial,name+' intercepted arrow')
  }
  if (url.includes('dpp')){
    for (let i=0;i<3;i++) await use('Enter','next')
    const selected = await status()
    await page.locator('#lam').press('End')
    assert.equal(await index(),4)
    assert.notEqual(await status(),selected)
    assert.match(await status(),/A, B, C/)
    // At λ = 1 MMR picks A, B, C. det(L) = (0.95 * 0.90 * 0.85)^2 * 0.342.
    assert.match(await status(),/0\.1806/)
  }
  await use('Enter','reset')
  assert.equal(await index(),0)
  return fields.length
}

async function check(){
  const browser = await chromium.launch({channel:'chrome',headless:true})
  const errors = []
  let count = 0, fields = 0
  try {
    await Promise.all(['zh','en'].flatMap(lang=>[false,true].map(async embed=>{
      const page = await browser.newPage({viewport:{width:embed?375:1160,height:760}})
      const cdp = await page.context().newCDPSession(page)
      page.on('pageerror',err=>errors.push([page.url(),err.message]))
      page.setDefaultTimeout(2500)
      const dir = path.resolve(__dirname,'../src',lang,'viz')
      const files = fs.readdirSync(dir).filter(n=>n.endsWith('.html'))
      assert(files.length>0)
      for(const file of files){
        const url = 'https://viz.test/'+lang+'/'+file+(embed?'?embed':'')
        try {
          const inputs = await checkPage(page, cdp, url, fs.readFileSync(path.join(dir,file),'utf8'), embed)
          fields += inputs
          count++
        } catch (e) {errors.push([url,e.stack.split('\n').slice(0,8)])}
      }
    })))
  } finally { await browser.close() }
  console.log({count,fields,failures:errors.length})
  if (errors.length) {
    console.log(JSON.stringify(errors,null,2))
    process.exitCode = 1
  }
}
check().catch(e=>{console.error(e);process.exitCode=1})
