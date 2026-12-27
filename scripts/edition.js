// Both summaries use identical chapter paths. Preserve the chapter when reading offline.
(() => {
  const controls = document.querySelector('.menu-bar .right-buttons')
  const language = document.documentElement.lang.startsWith('zh') ? 'zh' : 'en'
  const other = language === 'zh' ? 'en' : 'zh'
  const url = new URL(location.href)
  const parts = url.pathname.split('/')
  const index = parts.lastIndexOf(language)
  if (!controls || index < 0) return
  parts[index] = other
  url.pathname = parts.join('/')
  url.hash = ''
  url.search = ''
  const link = document.createElement('a')
  link.className = 'edition-switch'
  link.href = url.href
  link.hreflang = other
  link.lang = other
  link.textContent = other === 'en' ? 'English' : '中文'
  link.title = other === 'en' ? 'Read this chapter in English' : '阅读本章中文版'
  link.setAttribute('aria-label', link.title)
  controls.prepend(link)
})()
