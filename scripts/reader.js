// Preserve mdBook's native checkbox viewer as a fallback when JavaScript is off.
;(() => {
  const main = document.querySelector('main')
  if (!main || !window.HTMLDialogElement || !main.querySelector('.checkbox-label > img[src$=".svg"]')) return
  const zh = document.documentElement.lang.startsWith('zh')
  const text = (cn, en) => zh ? cn : en
  const dialog = document.createElement('dialog')
  dialog.className = 'diagram-reader'
  dialog.setAttribute('aria-label', text('查看图解', 'Diagram viewer'))
  dialog.innerHTML = `<div class="diagram-controls">
    <button type="button" aria-label="${text('缩小', 'Zoom out')}">−</button>
    <button type="button">${text('全图', 'Fit')}</button>
    <button type="button" aria-label="${text('放大', 'Zoom in')}">+</button>
    <button type="button">${text('关闭', 'Close')}</button>
  </div><div class="diagram-scroll" tabindex="0" autofocus><img alt=""></div>`
  document.body.append(dialog)
  const pane = dialog.querySelector('.diagram-scroll')
  const pic = pane.firstElementChild
  const [minus, fit, plus, close] = dialog.querySelectorAll('button')
  let zoom = 1
  function resize(value, reset = false) {
    const previous = zoom
    zoom = Math.max(1, Math.min(6, value))
    const centerX = pane.scrollLeft + pane.clientWidth / 2
    const centerY = pane.scrollTop + pane.clientHeight / 2
    pic.style.width = zoom * 100 + '%'
    pane.scrollTo(reset ? 0 : centerX * zoom / previous - pane.clientWidth / 2,
                  reset ? 0 : centerY * zoom / previous - pane.clientHeight / 2)
    minus.disabled = zoom === 1
    plus.disabled = zoom === 6
  }
  minus.onclick = () => resize(zoom - 0.5)
  plus.onclick = () => resize(zoom + 0.5)
  fit.onclick = () => resize(1, true)
  close.onclick = () => dialog.close()
  dialog.addEventListener('keydown', event => event.stopPropagation())
  dialog.onclick = event => {
    if (event.target === dialog || event.target === pic) dialog.close()
  }
  main.addEventListener('change', event => {
    const box = event.target
    if (!box.matches('.checkbox-img:checked')) return
    const source = box.nextElementSibling
    if (!source?.matches('img[src$=".svg"]')) return
    box.checked = false
    pic.alt = source.alt
    pic.src = source.currentSrc || source.src
    dialog.showModal()
    // Leave the labels readable even on a narrow screen. Fit restores the overview.
    resize(Math.max(1, 1040 / pane.clientWidth), true)
  })
})()


// The translations share a lesson outline but have different mdBook permalinks.
;(() => {
  const sections = [...document.querySelectorAll('main > h2[id]')]
  if (!sections.length || location.pathname.endsWith('/print.html')) return
  function key(heading) {
    const title = heading.textContent.trim().replace(/^[^\p{L}\d]+/u, '')
    if (/^(参考文献|参考资料|references|further reading)$/i.test(title)) return 'references'
    if (/^(小结|本章小结|本章总结|summary|chapter summary)$/i.test(title)) return 'summary'
    if (/^(思考练习|思考题|动手练习|thinking exercises?|practice problems)$/i.test(title)) return 'practice'
    if (/^(本章练习|chapter exercises)$/i.test(title)) return 'exercises'
    return ''
  }
  // Some editions have an extra exercise or bibliography. Don't count those as lessons.
  const outline = sections.filter(h => !key(h))
  const destinations = new Map()
  sections.forEach(h => {
    const part = key(h) || `${outline.length}-${outline.indexOf(h) + 1}`
    const hash = '#read-section-' + part
    destinations.set(hash, destinations.has(hash) ? null : h)
  })

  function restore() {
    if (!location.hash.startsWith('#read-section-')) return
    const heading = destinations.get(location.hash)
    // If the target edition has a different outline, keep the chapter link.
    const url = new URL(location.href)
    url.hash = heading ? heading.id : ''
    history.replaceState(history.state, '', url.href)
    if (heading) heading.scrollIntoView({ block: 'start', behavior: 'instant' })
  }
  if (document.readyState === 'complete') restore()
  else window.addEventListener('load', restore, { once: true })

  function prepare(event) {
    const link = event.target.closest('.edition-switch, .lang-toggle')
    if (!link) return
    let current
    if (scrollY > 0) {
      for (const h of sections) {
        if (h.getBoundingClientRect().top > 110) break
        current = h
      }
    }
    link.hash = ''
    for (const [hash, h] of destinations) {
      if (current === h) link.hash = hash
    }
  }
  for (const type of ['pointerdown', 'click', 'contextmenu', 'focusin']) {
    document.addEventListener(type, prepare, true)
  }
})()
