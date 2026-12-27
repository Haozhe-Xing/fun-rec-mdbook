// The iframe owns its clicks. Give readers a separate native control to enlarge it.
(() => {
  const zh = document.documentElement.lang.startsWith('zh')
  const label = zh ? '放大演示' : 'Enlarge demo'
  document.querySelectorAll("iframe[src*='viz/']").forEach(frame => {
    const title = frame.closest('section')?.querySelector('h2,h3')?.textContent || document.title
    if (!frame.title) frame.title = (zh ? '互动演示 · ' : 'Interactive demo · ') + title
    const open = document.createElement('button')
    open.className = 'viz-open'
    open.type = 'button'
    open.textContent = label + ' ↗'
    open.setAttribute('aria-haspopup', 'dialog')
    frame.before(open)
    open.addEventListener('click', () => {
      const dialog = document.createElement('dialog')
      dialog.className = 'viz-dialog'
      dialog.setAttribute('aria-label', frame.title)
      const close = document.createElement('button')
      close.className = 'viz-open'
      close.textContent = zh ? '关闭 ×' : 'Close ×'
      close.onclick = () => dialog.close()
      const enlarged = document.createElement('iframe')
      enlarged.title = frame.title
      const target = new URL(frame.src)
      target.searchParams.delete('embed')
      enlarged.src = target.href
      dialog.append(close, enlarged)
      document.body.append(dialog)
      dialog.addEventListener('close', () => {
        dialog.remove()
        open.focus()
      })
      dialog.showModal()
    })
  })
})()
