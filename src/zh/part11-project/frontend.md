<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">约 26 分钟</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">中级</span>
</div>

# 前端与交互

> 请先读完 [11.4](./online-pipeline.md) 的推荐 API。本节展示前端如何调用该 API，并把用户行为反馈回系统形成闭环。

小林连续输入“蜘”“蜘蛛”“蜘蛛侠”。如果第一次查询最晚才回来，屏幕上该显示哪一组结果？首页也有同样的问题，用户退出后，刚刚发出的推荐请求可能仍在路上。

读完本章，你将能够：

- 列出前端技术栈（Vue 3 / Tailwind / Pinia / Vue Router / Axios）与五类核心页面
- 用路由 `meta` + `beforeEach` 守卫实现登录/游客权限控制
- 描述 MovieCard / MovieRow / StarRating 三个核心组件的设计要点
- 解释首页如何按登录状态条件渲染「For You」、登录后自动加载推荐
- 用 Pinia 集中管理认证状态、用防抖（debounce）控制搜索请求频率
- 说明注册页偏好类型如何驱动冷启动策略
- 完成 4 道分层练习题

---

## 11.5.0 前端概述

本项目前端技术栈：

| 技术 | 用途 |
|------|------|
| Vue.js 3 | 渐进式 JS 框架，用 Composition API |
| Tailwind CSS | CSS 框架，类名快速写样式 |
| Pinia | 状态管理库，管用户认证状态 |
| Vue Router | 路由管理，处理页面导航 |
| Axios | HTTP 客户端，与后端 API 通信 |

核心页面：首页（个性化推荐/热门/分类）、电影详情页（信息+评分）、认证页（登录/注册）、个人中心（历史/偏好）、搜索（全局实时搜索）。

![前端五大页面与角色：展示 + 行为采集，形成数据闭环](../images/part11-frontend-pages.svg)

> 本节的三个例子可以分别验证。登录要等到用户资料就绪，首页只展示当前用户的推荐，搜索框只接受最近一次输入的结果。

---

## 11.5.1 项目结构与路由配置

目录结构：`components/`（可复用）、`views/`（页面级）、`services/`（API）、`stores/`（状态）。

```javascript
const routes = [
  { path: '/', name: 'Home', component: Home },
  { path: '/movie/:id', name: 'MovieDetail', component: MovieDetail, props: true },
  { path: '/search', name: 'Search', component: Search },
  { path: '/auth', name: 'Auth', component: Auth, meta: { guest: true } },
  { path: '/profile', name: 'Profile', component: Profile, meta: { requiresAuth: true } },
]
```

`meta` 标记访问权限，导航守卫 `beforeEach` 在跳转前检查：

```javascript
router.beforeEach((to) => {
  const auth = useAuthStore()
  if (to.meta.requiresAuth && !auth.isAuthenticated) return '/auth'
  if (to.meta.guest && auth.isAuthenticated) return '/'
})
```

在安装路由前，先安装 Pinia 并等待下文 `useAuthStore().restore()` 完成，避免刷新时把仍在加载资料的用户带到登录页。守卫只决定跳转，后端对每次请求单独鉴权。

---

## 11.5.2 核心组件设计

**电影卡片 MovieCard** ：最基础单元，接收 `movie` 与 `width`，显示海报/标题/年份/评分。设计要点：整卡用 `<router-link>` 可点击；`loading="lazy"` 懒加载图；`@error` 监听失败显示占位；`group-hover` 悬停显详情。

**电影横向列表 MovieRow** ：把多个卡片组织成可横滚列表（类 Netflix）。用 `ref` 引用 DOM 滚动容器，据滚动位置动态显箭头：

```javascript
import { ref } from 'vue'
const scrollContainer = ref(null)
const showLeftArrow = ref(false)
const showRightArrow = ref(true)
const updateArrows = () => {
  const { scrollLeft, scrollWidth, clientWidth } = scrollContainer.value
  showLeftArrow.value = scrollLeft > 0
  showRightArrow.value = scrollLeft < scrollWidth - clientWidth - 10   // ← KEY LINE: 据滚动位置控制箭头
}
```

**StarRating。** 页面用 1–10 分。原始 3 星导入后对应 6 分，原始 5 星对应 10 分。用户输入的 4 分已经在十分制上，不再乘 2。下例用 0 表示尚未选择，保存前要检查有效范围。悬停时预览，不改变已保存的分数。

```javascript
const hoverRating = ref(0)
const userRating = ref(0)
const getStarClass = (star) => {
  const currentRating = hoverRating.value || userRating.value          // ← KEY LINE: 悬停优先于已存分
  return star <= currentRating ? 'text-yellow-400' : 'text-gray-600'
}
```

---

## 11.5.3 首页

首次进入首页时用户可能已经登录。让 [Vue 的监听器](https://vuejs.org/guide/essentials/watchers.html)立即检查一次当前用户 ID。退出、换账号或离开页面时，清理函数让旧请求失效，避免它覆盖新页面。

```javascript
import { ref, watch } from 'vue'
import { useAuthStore } from '../stores/auth'
import { movieApi } from '../services/api'

const auth = useAuthStore()
const forYouMovies = ref([])
const loadingForYou = ref(false)
const forYouError = ref(false)

watch(() => auth.isAuthenticated ? auth.user.user_id : null,
  async (id, previous, onCleanup) => {
    let current = true
    onCleanup(() => { current = false })
    forYouMovies.value = []
    forYouError.value = false
    loadingForYou.value = id != null
    if (id == null) return
    try {
      const films = await movieApi.getRecommendations()
      if (current) forYouMovies.value = films
    } catch (error) {
      if (current) forYouError.value = true
    } finally {
      if (current) loadingForYou.value = false
    }
  }, { immediate: true })
```

登录时显示 “For You”。如果返回的是空数组，可以展示热门电影。如果 `forYouError` 为真，告诉用户暂时无法加载并允许重试。空列表和失败需要不同的提示。

---

## 11.5.4 电影详情页

从 `/movie/123` 取出 `route.params.id`。以下节选假定 API 模块还提供 `getMovie` 和 `getMovieCast`。演员列表请求失败时仍可展示影片本身。

```javascript
import { ref } from 'vue'
import { useRoute } from 'vue-router'
import { movieApi } from '../services/api'
const movie = ref(null)
const cast = ref([])
const route = useRoute()
const fetchMovieDetails = async () => {
  const movieId = route.params.id                                  // ← KEY LINE: 从路由取电影 ID
  const movieResponse = await movieApi.getMovie(movieId)
  movie.value = movieResponse.data
  cast.value = []
  try {
    const castResponse = await movieApi.getMovieCast(movieId)
    cast.value = castResponse.data.cast
  } catch (error) {
    // 静默处理：无演员数据不影响显示
  }
}
const handleRated = (rating) => {
  fetchMovieDetails()                          // ← KEY LINE: 评分后刷新以更新平均评分
}
```

评分写入成功后重新读取影片详情，并按时间追加该用户的记录。UCB 只在展示观察窗结束时结算一次。

![数据流闭环：前端评分/浏览/搜索 → 后端 → 特征更新 → 下一次推荐](../images/part11-data-loop.svg)

---

## 11.5.5 API 集成与状态管理

**一次请求，只传两个数量。** 服务端从认证信息确定身份。下面只展示本节所需的 API。`api` 在本机开发时可用 `VITE_API_URL` 指定后端，部署时默认由同源反向代理转发 `/api`。

```javascript
import axios from 'axios'

const origin = import.meta.env.VITE_API_URL || ''
export const api = axios.create({ baseURL: origin + '/api', timeout: 10000 })

export const movieApi = {
  async getRecommendations(topK = 20, recallTopK = 100) {
    const { data } = await api.post('/recommendations/recommend',
      { top_k: topK, recall_top_k: recallTopK })
    if (!Array.isArray(data.recommendations)) throw new Error('Invalid response')
    return data.recommendations
  },
}
```

用 [11.4](./online-pipeline.md) 的样例响应，调用 `getRecommendations(1, 100)` 后，数组第一项的标题应为 `Orbit`。返回 `[]` 是合法结果。

**登录有两步。** 以下 Pinia 教学示例假设应用用同源会话恢复短期令牌，`/auth/session` 与 `/auth/login` 均返回 `access_token`，`/auth/me` 返回含 `user_id` 的资料。实际接入时将这三个接口适配到所用后端。令牌只保存在内存，刷新时再申请。

```javascript
import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { api } from '../services/api'

export const useAuthStore = defineStore('auth', () => {
  const token = ref(null)
  const user = ref(null)
  const isAuthenticated = computed(() => !!token.value && !!user.value)
  let attempt = 0

  function clear() {
    user.value = token.value = null
    delete api.defaults.headers.common.Authorization
  }

  async function identify(path, body) {
    const mine = ++attempt
    clear()
    try {
      const { data } = await api.post(path, body)
      if (mine !== attempt || !data.access_token) return false
      token.value = data.access_token
      api.defaults.headers.common.Authorization = 'Bearer ' + token.value
      const profile = await api.get('/auth/me')
      if (mine !== attempt) return false
      if (profile.data?.user_id == null) throw new Error('Missing user ID')
      user.value = profile.data
      return true
    } catch (error) {
      if (mine === attempt) clear()
      return false
    }
  }

  const login = (email, password) => identify('/auth/login', { email, password })
  const restore = () => identify('/auth/session')
  async function logout() {
    attempt++
    clear()
    await api.post('/auth/logout')
  }
  return { user, isAuthenticated, login, restore, logout }
})
```

收到令牌时 `user` 仍为空。只有资料返回并通过检查，`isAuthenticated` 才变为真。退出时立即清空本地状态，再由后端结束会话。若服务端退出失败，界面应提示用户重试。

---

## 11.5.6 搜索功能实现

输入停止 300 毫秒后再搜索。防抖能取消尚未发出的请求，已经发出的请求仍可能晚到。清理函数同时取消计时器、使旧结果失效。这里约定 `searchApi.searchMovies` 直接返回电影数组。

```javascript
import { ref, watch } from 'vue'
import { searchApi } from '../services/api'

const searchQuery = ref('')
const searchResults = ref([])
const isSearching = ref(false)
const searchError = ref(false)
watch(searchQuery, (input, previous, onCleanup) => {
  const query = input.trim()
  searchResults.value = []
  searchError.value = false
  isSearching.value = !!query
  if (!query) return
  let current = true
  const timer = setTimeout(async () => {
    try {
      const films = await searchApi.searchMovies(query)
      if (current) searchResults.value = films
    } catch (error) {
      if (current) searchError.value = true
    } finally {
      if (current) isSearching.value = false
    }
  }, 300)
  onCleanup(() => {
    current = false
    clearTimeout(timer)
  })
})
```

想象“蜘”已经发出请求，接着“蜘蛛侠”也发出请求，第二次却先返回。第一次的 `current` 已经变为假，不能再写结果。若用户清空输入，列表和加载状态都立即复位。

---

## 11.5.7 用户认证与冷启动

认证页含登录/注册表单，`isSignup` 切换。注册表单有「偏好类型」字段——与冷启动相关：新用户无历史，系统优先按偏好类型推荐。用 `reactive` 管多字段表单：

```javascript
import { reactive, ref } from 'vue'
const isSignup = ref(false)
const signupForm = reactive({
  email: '', password: '', gender: '', age: '',
  preferred_genres: [],                                // ← KEY LINE: 偏好类型列表，驱动冷启动
})
const toggleGenre = (genreName) => {
  const index = signupForm.preferred_genres.indexOf(genreName)
  if (index === -1) signupForm.preferred_genres.push(genreName)
  else signupForm.preferred_genres.splice(index, 1)
}
```

用户注册选的偏好类型存入数据库，供在线冷启动模块的 `PreferredGenreStrategy` 使用（见 [11.4](./online-pipeline.md)）。

> 下次调试时，先核对账号、请求体、返回数组，再看界面。给慢请求人为增加延迟，验证它不能覆盖后来输入的结果。

---

## 11.5 容易出错的地方

| 序号 | 误区 | 例子 | 原因 | 改法 |
|---|---------|---------|---------------|-----|
| 1 | 登录态用 props 层层传 | 每页单独传 user | 繁琐易漏、不同步 | Pinia 集中管理 |
| 2 | 搜索无防抖 | 每字符发请求 | 刷爆 API、卡顿 | 300ms 防抖 |
| 3 | 只用页面守卫 | 后端不检查身份 | 页面跳转不能代替鉴权 | 服务端独立鉴权 |
| 4 | 偏好类型不入库 | 注册完即丢 | 冷启动无个性化 | 存库供 PreferredGenreStrategy |
| 5 | 评分后不刷新 | 平均分不更新 | 用户困惑 | handleRated 重拉详情 |

---

## 本章小结

### 概念速查

| 概念 | 要点 | 用途 |
|---------|-----------|----------------|
| 技术栈 | Vue3/Tailwind/Pinia/Router/Axios | 贴近工业的轻量前端 |
| 路由守卫 | meta + beforeEach | 权限集中、页面解耦 |
| 核心组件 | Card/Row/StarRating | 可复用、响应式 |
| 条件渲染 | 登录才显 For You | 个性化 vs 游客 |
| Pinia | 会话恢复和响应式状态 | 跨组件共享登录态 |
| 防抖 | 停输 300ms 才请求 | 控搜索请求频率 |
| 数据闭环 | 评分/浏览/搜索回写 | 用后续请求检验推荐效果 |

### 常见问题

**Q1: 为什么用 Pinia 而不是 props 传登录态？**
> 答　登录态跨多组件（首页、详情、导航栏），props 层层传繁琐且易不同步。Pinia 单一 Store + 计算属性，任意组件 `useAuthStore()` 即用，自动响应式。

**Q2: 防抖 300ms 会不会让用户觉得慢？**
> 可能会。一次请求若用 200 毫秒，停下输入后总共要等约 500 毫秒。根据输入速度、请求成本和可接受等待时间调节防抖间隔。

**Q3: 前端怎么影响推荐？**
> 用户评分成功后，系统更新行为历史。下次请求可读取最新电影 ID，展示奖励则在观察窗结束时单独结算。

### 前后关联

- [11.4](./online-pipeline.md) 的 `POST /api/recommendations/recommend` 对应本节 `movieApi.getRecommendations`。
- **11.4** 的 `PreferredGenreStrategy` 消费本节注册时存的 `preferred_genres`。
- **11.1** 的技术选型在此落地为前端栈。
- **11.6** 把前端（Nginx 多阶段构建）容器化部署。

---

## 动手练习

**练习 11.5.1 — 路由守卫** 基础

资料已恢复、登录有效的用户访问 `/auth` 会怎样？未登录用户访问 `/profile` 呢？

<details>
<summary>查看解答</summary>

**答**　前者命中 `guest` 条件，返回 `/`。后者命中 `requiresAuth` 条件，返回 `/auth`。

**要点**
- meta 标记权限，守卫统一裁决。
- 已登录不重复看登录页，未登录先认证。

</details>

---

**练习 11.5.2 — 防抖行为** 基础

输入框依次产生“蜘”“蜘蛛”“蜘蛛侠”三个不同的值，间隔 50 毫秒。最后停留 1 秒。防抖 300 毫秒，发几次请求？间隔 400 毫秒呢？

<details>
<summary>查看解答</summary>

**答**　间隔 50 毫秒只发最后一次。间隔 400 毫秒时每次停顿都超过 300 毫秒，共发三次，但只有最后一轮的结果可以继续显示。

**要点**
- 防抖只在「停止输入」后触发。
- 输入越连续，请求越少。

</details>

---

**练习 11.5.3 — Pinia 响应式** 进阶

从未登录状态开始，先拿到令牌，稍后拿到资料。哪个时刻触发首页推荐？已经登录的用户刷新页面呢？

<details>
<summary>查看解答</summary>

**答**　收到令牌时 `user` 仍为空，条件不成立。资料到达后，监听到用户 ID 才加载。若组件挂载时资料已经恢复，`immediate: true` 让监听器同步检查当前状态。

</details>

---

**挑战题 · 补全数据闭环** 挑战

用户在详情页给电影打了 4 分（满分 10 分）。追踪这次评分怎样影响下一次请求，以及稍后如何计入 UCB。

<details>
<summary>提示</summary>

StarRating 提交 4 分。后端保存评分，把电影 ID 追加到 `user:{id}:history` 右端。下一次请求先看历史长度，达到 5 条才进入常规召回。若这次展示在窗口内最后一次评分为 4，结算时对应类型增加一次试验、0.4 奖励。

</details>
